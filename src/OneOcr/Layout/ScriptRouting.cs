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

    /// <summary>The crop of one line as the identifier sees it: 8-bit gray rows at the first recognizer's input height.</summary>
    internal delegate void CropLogger(ReadOnlySpan<byte> gray, int width, int height, bool vertical);

    /// <summary>Receives the crop of every line a probing pass hands to the identifier, for collecting identifier training data; null in normal use.</summary>
    internal static CropLogger? CropLog;

    /// <summary>Receives (script, confidence, width) for every line a probing pass identifies; a diagnostic hook for tuning, null in normal use.</summary>
    internal static Action<string?, float, int>? ProbeLog;

    /// <summary>
    /// An identifier names a script other than Latin, Greek and Cyrillic only with at least this probability for the line to be sent to that script's
    /// recognizer alone; a doubtful answer leaves the line to the competition among the allowed recognizers. On Latin pages the identifier names
    /// other scripts for short or faint lines, almost always with less than this.
    /// </summary>
    internal static float DecisiveConfidence = 0.9f;

    /// <summary>
    /// The page vote: every line adds its width times the identifier's confidence to the script it names. A page is read as a page of other
    /// scripts when lines in scripts beyond Latin, Greek and Cyrillic hold at least this share of the total weight. Measured with the shipped identifier: on 1,590 generated pages in 53 non-Latin sets the first vote's share was never under 0.388, and on 13 Latin sets with every family installed the highest share was 0.15 (a degraded scan with a few lines named Korean and Arabic with confidence over 0.9, which an earlier second rule, three such lines holding 5 %, turned into a page of other scripts). The second rule is gone.
    /// </summary>
    internal static double PageShare = 0.3;

    /// <summary>
    /// A decisive other-script line is confirmed when the recognizer of its script reads it with at least this calibrated confidence and as
    /// substantial text of its scripts (see <see cref="IsConfirmedReading"/>). Measured on the Latin dev sets with every family installed: the readings
    /// of grain and specks that held three letters or more scored 0.10 at most, and the only readings at 0.7 or more were single marks; real lines
    /// of the scripts score 0.5 to 1.0 (an Arabic recognizer is often unsure of a dense line, so the bar is not set near 0.9).
    /// </summary>
    internal static float VerifyConfidence = 0.5f;

    /// <summary>
    /// ... and the Latin recognizer reads the same crop with less than this confidence: a line that is really Latin, Greek or Cyrillic that the identifier
    /// misnamed reads well under the Latin recognizer and is not confirmed, while characters of another script come out of it as unsure noise.
    /// </summary>
    internal static float VerifyLatinMax = 0.5f;

    /// <summary>A confirming reading holds at least this many letters of the family's own scripts ...</summary>
    internal const int VerifyMinLetters = 3;

    /// <summary>
    /// Whether a reading is substantial text of the family's scripts: at least <see cref="VerifyMinLetters"/> letters of them, and no fewer than
    /// half of all its letters. A lone comma or mark read from a speck of a Latin page does not count (one such reading came with confidence 0.92).
    /// </summary>
    internal static bool IsConfirmedReading(LineWords line, IReadOnlyList<string> scripts)
    {
        int own = 0, letters = 0;
        foreach (RecognizedWord w in line.Words)
        {
            foreach (System.Text.Rune r in w.Text.EnumerateRunes())
            {
                if (System.Text.Rune.IsLetter(r))
                {
                    letters++;
                    if (scripts.Contains(ScriptCodes.Of(r)))
                    {
                        own++;
                    }
                }
            }
        }

        return own >= VerifyMinLetters && 2 * own >= letters;
    }

    /// <summary>
    /// Whether a reading is substantial text of a display: at least one digit, or at least two letters. A display shows digits, capitals and a few
    /// symbols and no running words, so the letter count that confirms a script's reading does not apply; a lone symbol read from a speck does not count.
    /// </summary>
    internal static bool IsConfirmedDisplayReading(LineWords line)
    {
        int digits = 0, letters = 0;
        foreach (RecognizedWord w in line.Words)
        {
            foreach (System.Text.Rune r in w.Text.EnumerateRunes())
            {
                if (System.Text.Rune.IsDigit(r))
                {
                    digits++;
                }
                else if (System.Text.Rune.IsLetter(r))
                {
                    letters++;
                }
            }
        }

        return digits >= 1 || letters >= 2;
    }

    /// <summary>
    /// The share of the vote weight that lines named in another script with at least <see cref="DecisiveConfidence"/> must hold before a page the Latin recognizer reads poorly
    /// is taken for a page of a script nobody installed and its lines are left unread (see <see cref="ProbeResult.ConfidentlyNonLatin"/>). Measured with the shipped identifier
    /// and no family installed: pages of Arabic, Hebrew, Japanese, Korean and Persian text 0.83 to 1.0; five Latin pictures that read poorly (a small stock list, a
    /// skewed page, a row of words in a small font) 0 to 0.37, the same pages that the half-sure lines alone (<see cref="PageShare"/>) called pages of other scripts.
    /// </summary>
    internal static double MissingShare = 0.6;

    /// <summary>
    /// Between this share and <see cref="MissingShare"/> a poorly read page gets the angle search first and is left unread only when the search finds nothing better. Dev pages in Chinese
    /// and Japanese that no installed recognizer reads put 0.15 to 0.6 of the weight on confident lines in 40 % of cases (Traditional Chinese scans: 0.2 to 0.4, the identifier
    /// names many of their lines with moderate confidence), and a skewed Latin picture put 0.37; a small Latin list 0.09 and a one-line picture 0, which stay on the Latin path.
    /// </summary>
    internal static double MissingFloor = 0.15;

    /// <summary>Confirmed lines that turn a page the share would call Latin into a page of other scripts.</summary>
    internal static int MixedLines = 1;

    /// <summary>Receives (otherWeight, totalWeight, decisiveLines, lines) once per page vote; a diagnostic hook for tuning, null in normal use.</summary>
    internal static Action<double, double, int, int>? VoteLog;

    /// <summary>Receives (script, family confidence, Latin confidence, confirmed, family reading) for every line a probing pass reads to confirm an identifier answer; a diagnostic hook for tuning, null in normal use.</summary>
    internal static Action<string, float, float, bool, string>? VerifyLog;

    /// <summary>
    /// Whether a line an identifier names as Latin, Greek or Cyrillic is read by the Latin-family recognizers alone on a page of other
    /// scripts. Off: such a line competes with the other recognizers like any line without a decisive identifier answer.
    /// </summary>
    internal static bool LatinGuessRestricts;

    /// <summary>An identifier's answer needs at least this probability to decide a line.</summary>
    internal const float MinIdentification = 0.5f;

    private readonly bool[] _allowed;

    // Set on the routing of an engine that has no recognizer for scripts beyond Latin, Greek and Cyrillic (see CheckingMissing), on its clone that
    // votes (see Voting) and on the clone for a page the vote called a page of other scripts (see Decided).
    private bool _missing, _voting, _decided;

    // When set, a line the identifier did not decide competes only between these recognizers (see Restricted).
    private bool[]? _competes;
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

    /// <summary>The vote of a probing pass: what the identifier made of the lines of one page.</summary>
    internal sealed class ProbeResult
    {
        private readonly object _gate = new();
        private double _other, _total, _decisiveWeight;
        private int _lines, _decisive, _verified;
        private readonly Dictionary<string, double> _byScript = new(StringComparer.Ordinal);

        /// <summary>Weight of the lines the identifier named as each script (any confidence), by script name.</summary>
        public Dictionary<string, double> WeightByScript() { lock (_gate) { return new Dictionary<string, double>(_byScript, StringComparer.Ordinal); } }

        /// <summary>Lines identified.</summary>
        public int Lines { get { lock (_gate) { return _lines; } } }

        /// <summary>Weight of the lines named in a script beyond Latin, Greek and Cyrillic.</summary>
        public double OtherWeight { get { lock (_gate) { return _other; } } }

        /// <summary>Weight of all lines.</summary>
        public double TotalWeight { get { lock (_gate) { return _total; } } }

        /// <summary>Lines named as another script with at least <see cref="DecisiveConfidence"/>.</summary>
        public int DecisiveLines { get { lock (_gate) { return _decisive; } } }

        /// <summary>Lines the identifier named as another script with at least <see cref="DecisiveConfidence"/> and whose reading confirmed it (see <see cref="CountVerified"/>).</summary>
        public int Verified { get { lock (_gate) { return _verified; } } }

        /// <summary>
        /// Whether the page is read as a page of other scripts: lines in scripts beyond Latin, Greek and Cyrillic hold at least <see cref="PageShare"/>
        /// of the vote weight, or at least <see cref="MixedLines"/> lines were confirmed by a reading (a page of mixed scripts whose other-script
        /// lines hold less than the share, such as a Chinese page with an English abstract or an English page with a Chinese table).
        /// </summary>
        public bool NonLatin
        {
            get
            {
                lock (_gate)
                {
                    return _total > 0 && (_other >= PageShare * _total || _verified >= MixedLines);
                }
            }
        }

        /// <summary>
        /// Whether the lines named in another script with at least <see cref="DecisiveConfidence"/> hold at least <see cref="MissingShare"/> of the vote weight: the evidence
        /// an engine that cannot read those scripts needs before it leaves lines unread (see <see cref="CheckingMissing"/>). Unlike <see cref="NonLatin"/> it
        /// ignores lines the identifier is only half sure of, which it names as Arabic or Hebrew on short and odd Latin lines.
        /// </summary>
        public bool ConfidentlyNonLatin
        {
            get
            {
                lock (_gate)
                {
                    return _total > 0 && _decisiveWeight >= MissingShare * _total;
                }
            }
        }

        /// <summary>
        /// Whether the confident lines hold at least <see cref="MissingFloor"/> of the vote weight, but not enough for <see cref="ConfidentlyNonLatin"/>: a page that may be in a
        /// script nobody installed, or a Latin picture the identifier is confused by. The page is given the angle search before it is left unread.
        /// </summary>
        public bool PossiblyNonLatin
        {
            get
            {
                lock (_gate)
                {
                    return _total > 0 && _decisiveWeight >= MissingFloor * _total;
                }
            }
        }

        internal void AddVerified(int lines)
        {
            lock (_gate)
            {
                _verified += lines;
            }
        }

        internal void Add(bool other, bool decisive, double weight, string? script = null)
        {
            lock (_gate)
            {
                if (!string.IsNullOrEmpty(script))
                {
                    _byScript[script] = _byScript.GetValueOrDefault(script) + weight;
                }

                _lines++;
                _total += weight;
                if (other)
                {
                    _other += weight;
                }

                if (decisive)
                {
                    _decisive++;
                    _decisiveWeight += weight;
                }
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

    /// <summary>Whether the call's languages name a script that only a non-Latin recognizer reads, which settles the page vote in favour of family routing.</summary>
    public bool LanguagesNeedFamily
    {
        get
        {
            if (_wanted is null)
            {
                return false;
            }

            for (int f = 0; f < Families.Count; f++)
            {
                if (_allowed[f] && !Families[f].IsLatinFamily && !Families[f].IsDisplay)
                {
                    return true;
                }
            }

            return false;
        }
    }

    /// <summary>Whether the call's languages are given; they replace the page vote.</summary>
    public bool HasLanguages => _wanted is not null;

    /// <summary>
    /// The routing for a page of Latin lines: only the Latin-family recognizers read, with no identifier, so the page takes the same path as
    /// with no other recognizer installed. Null when that path needs no routing at all (the engine's own recognizer is allowed).
    /// </summary>
    public ScriptRouting? LatinOnly()
    {
        var allowed = new bool[Families.Count];
        bool others = false;
        for (int f = 0; f < allowed.Length; f++)
        {
            allowed[f] = _allowed[f] && Families[f].IsLatinFamily;
            others |= f > 0 && allowed[f];
        }

        if (allowed[0] && !others)
        {
            return null;
        }

        return new ScriptRouting(Families, null, allowed, _wanted, UncoveredTags);
    }

    /// <summary>
    /// The routing for a page the vote called a page of other scripts: a line the identifier is not sure of (under <see cref="DecisiveConfidence"/>) is read by the
    /// installed recognizers except the ones in <see cref="ShareGated"/>, which take part only when their scripts hold at least <see cref="CompeteShare"/> of the
    /// page's vote weight. Faint or noisy lines on a page of Japanese text were otherwise read by the Hebrew recognizer, which found letters in the grain
    /// with more confidence than the right recognizer had in the line (Japanese scans with all four families: 8.28 % CER, 3.89 % with this rule, CJK alone 4.23 %).
    /// </summary>
    public ScriptRouting Restricted(ProbeResult seen)
    {
        Dictionary<string, double> weights = seen.WeightByScript();
        double total = seen.TotalWeight;
        var competes = new bool[Families.Count];
        for (int f = 0; f < competes.Length; f++)
        {
            double w = 0;
            foreach ((string script, double weight) in weights)
            {
                if (Covers(Families[f], script))
                {
                    w += weight;
                }
            }

            // Only a recognizer on the gated list needs its share: on the pages measured, an Arabic or Indic recognizer taking an unsure strip
            // helps (it reads the specks the noise rule then drops), while the Hebrew one reads grain as letters and keeps it.
            bool gated = Families[f].Scripts.Any(static c => ShareGated.Contains(c));
            competes[f] = !Families[f].IsDisplay && (Families[f].IsLatinFamily || !gated || (total > 0 && w >= CompeteShare * total));
        }

        var copy = (ScriptRouting)MemberwiseClone();
        copy._competes = competes;
        return copy;
    }

    /// <summary>The share of a page's vote weight a script needs for its recognizer to compete for the lines the identifier is unsure of.</summary>
    internal static double CompeteShare = 0.1;

    /// <summary>The scripts whose recognizers compete for unsure lines only when they hold <see cref="CompeteShare"/> of the vote.</summary>
    internal static readonly string[] ShareGated = ["Hebr"];

    /// <summary>The recognizers, the engine's own first.</summary>
    public IReadOnlyList<LineRecognizer> Families { get; }

    public IScriptIdentifier? Identifier { get; }

    /// <summary>The language tags of the call none of whose scripts any installed recognizer reads.</summary>
    public IReadOnlyList<string> UncoveredTags { get; }

    /// <summary>
    /// Whether a page is read Latin-first: several recognizers are installed, no identifier says which script a line is in, and the call names no languages.
    /// </summary>
    public bool LatinFirst => LatinFirstGate && Identifier is null && _wanted is null && Families.Count > 1 && Families[0].IsLatinFamily;

    /// <summary>Whether engines without an identifier read pages Latin-first (see <see cref="LatinFirst"/>); turned off by tests of the competition between recognizers.</summary>
    internal static bool LatinFirstGate = true;

    /// <summary>
    /// A page read by the Latin recognizer alone is a page of Latin, Greek and Cyrillic text when at least this share of its characters lie in words of
    /// <see cref="PageAngleSearch.ConfidentWord"/> confidence or more: the share under which the page would be turned and read again anyway. A page of other
    /// scripts comes out of a Latin recognizer as unsure noise.
    /// </summary>
    internal static double LatinPageShare => PageAngleSearch.DoubtShare;

    /// <summary>Receives (share, characters) of every Latin-first page; a diagnostic hook for tuning, null in normal use.</summary>
    internal static Action<double, long>? LatinPageLog;

    /// <summary>Whether a page read by the Latin recognizer alone is a page of Latin text (see <see cref="LatinPageShare"/>); a page with no text is not (a page of marks or of a script it cannot read comes out empty).</summary>
    internal static bool IsLatinPage(OcrPage page)
    {
        long all = 0, sure = 0;
        foreach (OcrWord w in page.Words)
        {
            all += w.Text.Length;
            if (w.Confidence >= PageAngleSearch.ConfidentWord)
            {
                sure += w.Text.Length;
            }
        }

        double share = all == 0 ? 0 : (double)sure / all;
        LatinPageLog?.Invoke(share, all);
        return share >= LatinPageShare;
    }

    /// <summary>
    /// True when nothing changes for horizontal lines: one recognizer, allowed, and no identifier, or one that is only waiting to be asked
    /// about a page the Latin recognizer reads poorly (see <see cref="CheckingMissing"/>).
    /// </summary>
    public bool IsPlain => Families.Count == 1 && _allowed[0] && (Identifier is null || CheckingMissing) && Families[0].IsLatinFamily;

    /// <summary>
    /// Whether this routing belongs to an engine with no recognizer for other scripts that still asks the identifier, but only for a page whose
    /// Latin reading is weak: a page the Latin recognizer reads with confidence cannot be a page of text it does not know, so it costs nothing
    /// and reads as before. A weak page is put to the page vote (<see cref="Voting"/>); a page of other scripts is read again with its lines in
    /// scripts nobody reads left unread (<see cref="Decided"/>).
    /// </summary>
    public bool CheckingMissing => _missing && !_voting && !_decided;

    /// <summary>Whether this routing is the one that votes on a page: the page vote runs even though one recognizer is installed.</summary>
    public bool IsVoting => _voting;

    /// <summary>Whether the page vote has been taken and this routing is for the page it called a page of other scripts.</summary>
    public bool IsDecided => _decided;

    /// <summary>A copy of this routing that takes the page vote (see <see cref="CheckingMissing"/>).</summary>
    public ScriptRouting Voting()
    {
        var copy = (ScriptRouting)MemberwiseClone();
        copy._voting = true;
        return copy;
    }

    /// <summary>The routing for a page of other scripts found by <see cref="Voting"/>: lines the identifier names in a script no recognizer reads are left unread.</summary>
    public ScriptRouting Decided(ProbeResult seen)
    {
        ScriptRouting copy = Restricted(seen);
        copy._voting = false;
        copy._decided = true;
        return copy;
    }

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
    public static ScriptRouting? Create(LineRecognizer primary, IReadOnlyList<LineRecognizer> extras, IScriptIdentifier? identifier, IReadOnlyList<string>? languages, bool checkMissing = false)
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
            allowed[f] = wanted is null || families[f].IsDisplay || Array.Exists(wanted, code => Covers(families[f], code));
        }

        return new ScriptRouting(families, identifier, allowed, wanted, uncovered) { _missing = checkMissing && identifier is not null && !hasLanguages };
    }

    /// <summary>
    /// The routing of the display look: only the display recognizer reads, and only lines the identifier names as display lines; every other line is left unread.
    /// The page vote is not taken (the routing is already decided).
    /// </summary>
    public static ScriptRouting ForDisplays(LineRecognizer primary, LineRecognizer display, IScriptIdentifier identifier) =>
        new([primary, display], identifier, [false, true], null, []) { _decided = true, IsDisplayLook = true };

    /// <summary>Whether this is the routing of the display look: its lines are the detector's boxes as they are (see <see cref="DetectorLines.Locate"/>).</summary>
    public bool IsDisplayLook { get; private init; }

    private static bool Covers(LineRecognizer family, string script) => family.Scripts.Contains(script);

    /// <summary>The identifier's confidence a line needs to be left unread because its script is one no allowed recognizer reads.</summary>
    internal static float UncoveredConfidence = 0.5f;

    // Whether an allowed recognizer reads the script.
    private bool CoveredByAllowed(string script)
    {
        for (int f = 0; f < Families.Count; f++)
        {
            if (_allowed[f] && Covers(Families[f], script))
            {
                return true;
            }
        }

        return false;
    }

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
            return Probe(primary, vertical, prepare, release, cancellationToken);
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
                ScriptGuess guess = IdentifyLine(gray, primary[k].Width, primaryHeight, vertical[k]);
                ProbeLog?.Invoke(guess.Script, guess.Confidence, primary[k].Width);
                CropLog?.Invoke(gray, primary[k].Width, primaryHeight, vertical[k]);
                if (!string.IsNullOrEmpty(guess.Script) && guess.Confidence >= (Array.IndexOf(ScriptCodes.LatinFamily, guess.Script) < 0 ? DecisiveConfidence : MinIdentification)
                    && (LatinGuessRestricts || Array.IndexOf(ScriptCodes.LatinFamily, guess.Script) < 0))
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
                else if (!string.IsNullOrEmpty(guess.Script) && guess.Confidence >= UncoveredConfidence && Array.IndexOf(ScriptCodes.LatinFamily, guess.Script) < 0 && !CoveredByAllowed(guess.Script))
                {
                    // A line named in a script no allowed recognizer reads is left unread even when the identifier is not sure enough to decide routing:
                    // the recognizers that are installed read such a line as noise.
                    decided[k] = true;
                    done[k] = true;
                    unread.AddOrUpdate(guess.Script, 1, static (_, c) => c + 1);
                }
            }

            if (!decided[k])
            {
                // The display recognizer reads only lines the identifier names as display lines; offered an ordinary line it would answer with digits and capitals.
                for (int f = 0; f < famCount; f++)
                {
                    if (Families[f].IsDisplay)
                    {
                        mask[k, f] = false;
                    }
                }
            }

            if (!decided[k] && _competes is not null)
            {
                for (int f = 0; f < famCount; f++)
                {
                    mask[k, f] &= _competes[f];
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
                    images[i] = new LineImage(cut.Pixels, cut.Width, primary[k].Vertical);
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

    // The identifier's answer for one line. A display answer means nothing when no display recognizer is installed (an identifier that knows the class is
    // shipped before, or without, the model that reads it), and is then taken as no answer, so such an engine reads every line as it did without the class.
    private ScriptGuess IdentifyLine(ReadOnlySpan<byte> gray, int width, int height, bool vertical)
    {
        ScriptGuess guess = Identifier!.Identify(gray, width, height, vertical);
        return guess.Script == ScriptCodes.Display && !HasDisplay ? default : guess;
    }

    private bool HasDisplay
    {
        get
        {
            for (int f = 0; f < Families.Count; f++)
            {
                if (Families[f].IsDisplay)
                {
                    return true;
                }
            }

            return false;
        }
    }

    private RoutedLine[] Probe(ReadOnlySpan<LineImage> primary, bool[] vertical, Func<int, int, (Gray8[] Pixels, int Width)?> prepare, Action<Gray8[]> release, CancellationToken cancellationToken)
    {
        List<(int Line, int Family)>? candidates = null;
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
            CropLog?.Invoke(gray, primary[k].Width, primaryHeight, vertical[k]);
            long identifyClock = StageClock.Start();
            ScriptGuess guess = IdentifyLine(gray, primary[k].Width, primaryHeight, vertical[k]);
            StageClock.Stop("v4 identify (in v3)", identifyClock);
            ProbeLog?.Invoke(guess.Script, guess.Confidence, primary[k].Width);
            bool other = !string.IsNullOrEmpty(guess.Script) && Array.IndexOf(ScriptCodes.LatinFamily, guess.Script) < 0;
            bool decisive = other && guess.Confidence >= DecisiveConfidence;
            _probe!.Add(other, decisive, (double)primary[k].Width * guess.Confidence, guess.Script);
            if (decisive)
            {
                for (int f = 1; f < Families.Count; f++)
                {
                    if (_allowed[f] && !Families[f].IsLatinFamily && Covers(Families[f], guess.Script!) && (!vertical[k] || CanBeVertical(Families[f])))
                    {
                        (candidates ??= []).Add((k, f));
                        break;
                    }
                }
            }
        }

        if (candidates is not null)
        {
            long confirmClock = StageClock.Start();
            _probe!.AddVerified(CountVerified(primary, candidates, prepare, release, cancellationToken));
            StageClock.Stop("v5 confirm (in v3)", confirmClock);
        }

        return result;
    }

    /// <summary>
    /// Reads each candidate line with the recognizer of its script and with the Latin one, and counts the lines the family reads well in its own
    /// script while the Latin recognizer cannot read them (see <see cref="VerifyConfidence"/>, <see cref="VerifyLatinMax"/>). The identifier alone is
    /// not evidence enough: on Latin pages it names a few lines, mostly short or faint ones, as other scripts with confidence over 0.9.
    /// </summary>
    private int CountVerified(ReadOnlySpan<LineImage> primary, List<(int Line, int Family)> candidates, Func<int, int, (Gray8[] Pixels, int Width)?> prepare, Action<Gray8[]> release, CancellationToken cancellationToken)
    {
        int primaryHeight = Families[0].InputHeight;
        var latinImages = new LineImage[candidates.Count];
        for (int i = 0; i < candidates.Count; i++)
        {
            latinImages[i] = primary[candidates[i].Line];
        }

        LineWords[] latin = Families[0].RecognizeWordsGroup(latinImages, cancellationToken, withChars: true);
        int verified = 0;
        for (int f = 1; f < Families.Count; f++)
        {
            var picked = new List<int>();
            for (int i = 0; i < candidates.Count; i++)
            {
                if (candidates[i].Family == f)
                {
                    picked.Add(i);
                }
            }

            if (picked.Count == 0)
            {
                continue;
            }

            LineRecognizer family = Families[f];
            var images = new List<LineImage>(picked.Count);
            var owned = new List<Gray8[]>(picked.Count);
            var used = new List<int>(picked.Count);
            foreach (int i in picked)
            {
                int k = candidates[i].Line;
                if (family.InputHeight == primaryHeight)
                {
                    images.Add(primary[k]);
                    used.Add(i);
                }
                else if (prepare(k, family.InputHeight) is { } cut)
                {
                    images.Add(new LineImage(cut.Pixels, cut.Width, primary[k].Vertical));
                    owned.Add(cut.Pixels);
                    used.Add(i);
                }
            }

            try
            {
                if (images.Count == 0)
                {
                    continue;
                }

                LineWords[] read = family.RecognizeWordsGroup([.. images], cancellationToken, withChars: true);
                for (int j = 0; j < used.Count; j++)
                {
                    LineWords words = read[j];
                    float familyConfidence = Confidence(words), latinConfidence = Confidence(latin[used[j]]);
                    bool confirmed = (family.IsDisplay ? IsConfirmedDisplayReading(words) : IsConfirmedReading(words, family.Scripts)) && familyConfidence >= VerifyConfidence && latinConfidence < VerifyLatinMax;
                    if (VerifyLog is { } log)
                    {
                        log(family.Scripts.Count > 0 ? family.Scripts[0] : string.Empty, familyConfidence, latinConfidence, confirmed, string.Join(" ", words.Words.Select(static w => w.Text)));
                    }
                    if (confirmed)
                    {
                        verified++;
                    }
                }
            }
            finally
            {
                foreach (Gray8[] rented in owned)
                {
                    release(rented);
                }
            }
        }

        return verified;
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
