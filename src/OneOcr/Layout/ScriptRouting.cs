using System.Collections.Concurrent;
using OneImage;
using OneOcr.Kernels;
using OneOcr.Recognition;
using OneOcr.Scripts;

namespace OneOcr.Layout;

/// <summary>One line after routing: the words as read, the recognizer that read them, and the pixels they were read from.</summary>
internal readonly record struct RoutedLine(LineWords Words, int Family, LineImage Image, int Height, Gray8[]? Owned, string? Unread, bool RightToLeft);

/// <summary>
/// Chooses, for each line of a page, the recognizer that reads it. The primary recognizer is family 0; the others were added to the engine.
/// A line goes to the recognizers whose scripts the call's <see cref="OcrOptions.Languages"/> allow (all when none are given) and that can
/// read its orientation (only some read vertical text). With a script identifier the line goes to the one family that reads the script
/// found; without one every allowed family reads it and the reading with the highest calibrated confidence wins, the first family on a tie.
/// Lines whose script no allowed family reads are left unread and counted, never read by a recognizer that does not know the script.
/// </summary>
internal sealed class ScriptRouting
{
    /// <summary>
    /// Without an identifier, a line the first allowed family reads with at least this confidence is not offered to the others: a line that
    /// is already read well is almost always in that script, and offering it to every family multiplies the time of every page.
    /// </summary>
    internal static float StopConfidence = 0.95f;

    /// <summary>Receives (script, confidence, width) for every line a probing pass identifies; a diagnostic hook for tuning, null in normal use.</summary>
    internal static Action<string?, float, int>? ProbeLog;

    /// <summary>
    /// An identifier names a script other than Latin, Greek and Cyrillic only with at least this probability for the line to be sent to that script's
    /// recognizer alone; a doubtful answer leaves the line to the competition among the allowed recognizers. On Latin pages the identifier names
    /// other scripts for short or faint lines, almost always with less than this.
    /// </summary>
    internal static float DecisiveConfidence = 0.9f;

    /// <summary>The share of a page's lines that must be named as another script (with <see cref="DecisiveConfidence"/>) for the page rules for other scripts to apply.</summary>
    internal static double PageShare = 0.2;

    /// <summary>An identifier's answer needs at least this probability to decide a line.</summary>
    internal const float MinIdentification = 0.5f;

    private readonly bool[] _allowed;
    private readonly string[]? _wanted;
    private ProbeResult? _probe;

    private ScriptRouting(IReadOnlyList<LineRecognizer> families, IScriptIdentifier? identifier, bool[] allowed, string[]? wanted, IReadOnlyList<string> uncovered)
    {
        Families = families;
        Identifier = identifier;
        _allowed = allowed;
        _wanted = wanted;
        UncoveredTags = uncovered;
    }

    /// <summary>Whether a probing pass saw a line in a script beyond Latin, Greek and Cyrillic.</summary>
    internal sealed class ProbeResult
    {
        private int _lines, _other;

        /// <summary>Lines identified so far.</summary>
        public int Lines => Volatile.Read(ref _lines);

        /// <summary>Lines identified in a script beyond Latin, Greek and Cyrillic with at least <see cref="DecisiveConfidence"/>.</summary>
        public int Other => Volatile.Read(ref _other);

        /// <summary>Whether enough of the page's lines are in another script for the page rules for other scripts to apply (<see cref="PageShare"/>).</summary>
        public bool NonLatin => Other > 0 && Other >= Math.Ceiling(Lines * PageShare);

        internal void Add(bool other)
        {
            Interlocked.Increment(ref _lines);
            if (other)
            {
                Interlocked.Increment(ref _other);
            }
        }
    }

    /// <summary>
    /// A copy of this routing that only identifies: it reads nothing, asks the identifier about every line, and records in
    /// <paramref name="result"/> whether any line is in a script no Latin-family recognizer reads. The page reader runs one such pass to
    /// decide whether the page-level rules for other scripts apply to it at all.
    /// </summary>
    public ScriptRouting AsProbe(ProbeResult result)
    {
        var copy = (ScriptRouting)MemberwiseClone();
        copy._probe = result;
        return copy;
    }

    /// <summary>The recognizers, the engine's own first.</summary>
    public IReadOnlyList<LineRecognizer> Families { get; }

    public IScriptIdentifier? Identifier { get; }

    /// <summary>The language tags of the call none of whose scripts any installed recognizer reads.</summary>
    public IReadOnlyList<string> UncoveredTags { get; }

    /// <summary>True when nothing changes for horizontal lines: one recognizer, allowed, and no identifier.</summary>
    public bool IsPlain => Families.Count == 1 && _allowed[0] && Identifier is null && Families[0].IsLatinFamily;

    /// <summary>Whether any installed, allowed recognizer reads vertical text.</summary>
    public bool ReadsVertical
    {
        get
        {
            for (int f = 0; f < Families.Count; f++)
            {
                if (_allowed[f] && CanBeVertical(Families[f]))
                {
                    return true;
                }
            }

            return false;
        }
    }

    /// <summary>
    /// The routing of a call, or null when it would change nothing: no other recognizers, no identifier, no languages. The result is
    /// not null when languages are given, even with one recognizer, because they can exclude it.
    /// </summary>
    public static ScriptRouting? Create(LineRecognizer primary, IReadOnlyList<LineRecognizer> extras, IScriptIdentifier? identifier, IReadOnlyList<string>? languages)
    {
        bool hasLanguages = languages is { Count: > 0 };
        if (extras.Count == 0 && identifier is null && !hasLanguages && primary.IsLatinFamily)
        {
            return null;
        }

        var families = new List<LineRecognizer>(extras.Count + 1) { primary };
        families.AddRange(extras);
        string[]? wanted = null;
        var uncovered = new List<string>();
        var allowed = new bool[families.Count];
        if (hasLanguages)
        {
            var set = new List<string>();
            foreach (string tag in languages!)
            {
                string[] scripts = ScriptCodes.ForLanguage(tag) ?? [ScriptCodes.Latin];
                bool covered = false;
                foreach (string code in scripts)
                {
                    if (!set.Contains(code))
                    {
                        set.Add(code);
                    }

                    covered |= families.Exists(f => Covers(f, code));
                }

                if (!covered)
                {
                    uncovered.Add(tag);
                }
            }

            wanted = [.. set];
        }

        for (int f = 0; f < families.Count; f++)
        {
            allowed[f] = wanted is null || Array.Exists(wanted, code => Covers(families[f], code));
        }

        return new ScriptRouting(families, identifier, allowed, wanted, uncovered);
    }

    private static bool Covers(LineRecognizer family, string script) => family.Scripts.Contains(script);

    private static bool CanBeVertical(LineRecognizer family)
    {
        foreach (string code in family.Scripts)
        {
            if (ScriptCodes.CanBeVertical(code))
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>
    /// Reads the lines of one group. <paramref name="primary"/> holds each line cut at the primary recognizer's input height; <paramref name="prepare"/>
    /// cuts a line again at another height (returning null when it would be wider than the limit).
    /// </summary>
    public RoutedLine[] Read(
        ReadOnlySpan<LineImage> primary, bool[] vertical, Func<int, int, (Gray8[] Pixels, int Width)?> prepare, Action<Gray8[]> release,
        ConcurrentDictionary<string, int> unread, CancellationToken cancellationToken)
    {
        int n = primary.Length;
        int famCount = Families.Count;
        if (_probe is not null)
        {
            return Probe(primary, vertical);
        }
        var result = new RoutedLine[n];
        var mask = new bool[n, famCount];
        var decided = new bool[n];
        var best = new float[n];
        var done = new bool[n];
        Array.Fill(best, -1f);
        int primaryHeight = Families[0].InputHeight;
        for (int k = 0; k < n; k++)
        {
            for (int f = 0; f < famCount; f++)
            {
                mask[k, f] = _allowed[f] && (!vertical[k] || CanBeVertical(Families[f]));
            }

            if (Identifier is not null)
            {
                ReadOnlySpan<byte> gray = PixelSpans.AsBytes(primary[k].Pixels.AsSpan(0, primary[k].Width * primaryHeight));
                ScriptGuess guess = Identifier.Identify(gray, primary[k].Width, primaryHeight, vertical[k]);
                if (!string.IsNullOrEmpty(guess.Script) && guess.Confidence >= (Array.IndexOf(ScriptCodes.LatinFamily, guess.Script) < 0 ? DecisiveConfidence : MinIdentification))
                {
                    bool any = false;
                    for (int f = 0; f < famCount; f++)
                    {
                        mask[k, f] &= Covers(Families[f], guess.Script);
                        any |= mask[k, f];
                    }

                    decided[k] = true;
                    if (!any)
                    {
                        unread.AddOrUpdate(guess.Script, 1, static (_, c) => c + 1);
                        done[k] = true;
                    }
                }
            }

            if (!done[k] && !AnyFamily(mask, k, famCount))
            {
                unread.AddOrUpdate(vertical[k] ? "vertical" : "languages", 1, static (_, c) => c + 1);
                done[k] = true;
            }

            if (done[k])
            {
                result[k] = new RoutedLine(new LineWords(string.Empty, 0, []), 0, default, primaryHeight, null, "unread", false);
            }
        }

        var chosen = new int[n];
        Array.Fill(chosen, -1);
        var firstTried = new bool[n];
        for (int f = 0; f < famCount; f++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            LineRecognizer family = Families[f];
            var take = new List<int>(n);
            for (int k = 0; k < n; k++)
            {
                if (done[k] || !mask[k, f])
                {
                    continue;
                }

                // The first family a line is offered to always reads it; the others only when no identifier decided and the reading so far is not sure.
                if (!firstTried[k] || decided[k] || best[k] < StopConfidence)
                {
                    take.Add(k);
                }
            }

            if (take.Count == 0)
            {
                continue;
            }

            var images = new LineImage[take.Count];
            var owned = new Gray8[]?[take.Count];
            var usable = new List<int>(take.Count);
            for (int i = 0; i < take.Count; i++)
            {
                int k = take[i];
                // A vertical line was cut turned a quarter turn counter-clockwise for every family, so the pixels are the primary ones when the heights agree.
                if (family.InputHeight == primaryHeight)
                {
                    images[i] = primary[k];
                    usable.Add(i);
                }
                else if (prepare(k, family.InputHeight) is { } cut)
                {
                    images[i] = new LineImage(cut.Pixels, cut.Width);
                    owned[i] = cut.Pixels;
                    usable.Add(i);
                }
            }

            LineWords[] read = [];
            if (usable.Count > 0)
            {
                var subset = new LineImage[usable.Count];
                for (int j = 0; j < usable.Count; j++)
                {
                    subset[j] = images[usable[j]];
                }

                read = family.RecognizeWordsGroup(subset, cancellationToken, withChars: true);
            }

            var taken = new HashSet<int>();
            for (int j = 0; j < usable.Count; j++)
            {
                int i = usable[j], k = take[i];
                firstTried[k] = true;
                LineWords words = read[j];
                bool rtl = false;
                if (!family.IsLatinFamily)
                {
                    words = LogicalOrder.Apply(words, out rtl);
                }

                // A family recognizer must read the line mostly in its own scripts to take it from a recognizer that already read it:
                // digits, bullets, Latin words read with a few more points of confidence by a wide model are still
                // better left to the Latin one.
                float confidence = Confidence(words);
                if (chosen[k] >= 0 && !family.IsLatinFamily && !HasOwnScript(words, family))
                {
                    continue;
                }

                if (confidence > best[k])
                {
                    if (chosen[k] >= 0 && result[k].Owned is { } old)
                    {
                        release(old);
                    }

                    best[k] = confidence;
                    chosen[k] = f;
                    result[k] = new RoutedLine(words, f, images[i], family.InputHeight, owned[i], null, rtl);
                    taken.Add(i);
                }
            }

            for (int i = 0; i < take.Count; i++)
            {
                if (owned[i] is { } rented && !taken.Contains(i))
                {
                    release(rented);
                }
            }
        }

        for (int k = 0; k < n; k++)
        {
            if (!done[k] && chosen[k] < 0)
            {
                result[k] = new RoutedLine(new LineWords(string.Empty, 0, []), 0, default, primaryHeight, null, null, false);
            }
        }

        return result;
    }

    private RoutedLine[] Probe(ReadOnlySpan<LineImage> primary, bool[] vertical)
    {
        int primaryHeight = Families[0].InputHeight;
        var result = new RoutedLine[primary.Length];
        for (int k = 0; k < result.Length; k++)
        {
            result[k] = new RoutedLine(new LineWords(string.Empty, 0, []), 0, default, primaryHeight, null, null, false);
            if (Identifier is null)
            {
                continue;
            }

            ReadOnlySpan<byte> gray = PixelSpans.AsBytes(primary[k].Pixels.AsSpan(0, primary[k].Width * primaryHeight));
            ScriptGuess guess = Identifier.Identify(gray, primary[k].Width, primaryHeight, vertical[k]);
            ProbeLog?.Invoke(guess.Script, guess.Confidence, primary[k].Width);
            _probe!.Add(!string.IsNullOrEmpty(guess.Script) && guess.Confidence >= DecisiveConfidence && Array.IndexOf(ScriptCodes.LatinFamily, guess.Script) < 0);
        }

        return result;
    }

    /// <summary>
    /// Whether a reading holds a character of the family's own scripts. A line of digits, bullets or Latin words does not. (Requiring half
    /// of the characters or two of them kept more Latin pages unchanged but cost 3 pp CER on scanned and mixed CJK pages, where real
    /// lines carry digits and Latin runs beside the glyphs.)
    /// </summary>
    private static bool HasOwnScript(LineWords line, LineRecognizer family)
    {
        foreach (RecognizedWord w in line.Words)
        {
            foreach (System.Text.Rune r in w.Text.EnumerateRunes())
            {
                if (family.Scripts.Contains(ScriptCodes.Of(r)))
                {
                    return true;
                }
            }
        }

        return false;
    }

    private static bool AnyFamily(bool[,] mask, int k, int famCount)
    {
        for (int f = 0; f < famCount; f++)
        {
            if (mask[k, f])
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>The mean calibrated confidence of a line's words, weighted by length; 0 for a line with none.</summary>
    internal static float Confidence(LineWords line)
    {
        double weighted = 0, length = 0;
        foreach (RecognizedWord w in line.Words)
        {
            weighted += w.Confidence * (double)w.Text.Length;
            length += w.Text.Length;
        }

        return length == 0 ? 0f : (float)(weighted / length);
    }

    /// <summary>Warnings for the call's languages that no installed recognizer reads.</summary>
    public IEnumerable<OcrDiagnostic> LanguageNotes()
    {
        foreach (string tag in UncoveredTags)
        {
            string[] scripts = ScriptCodes.ForLanguage(tag) ?? [ScriptCodes.Latin];
            yield return Diag.Warn(
                OcrDiagnosticCodes.ScriptNotInstalled,
                $"No installed recognizer reads the script of language '{tag}' ({string.Join(", ", scripts)}); its lines are not read. Add one with OcrEngine.WithRecognizer or install the matching models package.");
        }
    }
}
