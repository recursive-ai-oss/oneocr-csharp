using System.Linq;
using OneOcr.Recognition;

namespace OneOcr.Layout;

/// <summary>
/// What to do with a line inside a display region that the display recognizer reads as nothing, or only with little confidence: the ordinary recognizer has already read the same
/// crop, and its reading is kept instead. Off unless a floor is set (measurements only).
/// </summary>
internal static class DisplayFallback
{
    /// <summary>
    /// Negative: off. Otherwise a display line whose reading has no word, or whose most confident word is below this value, is replaced by the ordinary recognizer's reading
    /// when that has a word.
    /// </summary>
    internal static double Floor = -1;

    /// <summary>Called with each crop handed to the display recognizer (pixels, width, height, crop box), for diagnostics.</summary>
    internal static Action<byte[], int, int, LineBox>? CropLog;

    /// <summary>
    /// 0: a display line's box is the ink of its read words. 1: the detector's (or refiner's) line box. 2: the union of both. 3 (default): each edge a blend of the two, weighted 0.75 towards the detector's box (<see cref="BoxBlend"/>).
    /// Truth boxes of readouts are often drawn around the whole readout, not around the ink that the reading found.
    /// </summary>
    internal static int BoxRule = 3;

    /// <summary>Weight of the detector's box in rule 3 (the read ink has the rest). Default 0.75.</summary>
    internal static double BoxBlend = 0.75;

    private static double Mix(double ink, double detector) => ink + (BoxBlend * (detector - ink));

    /// <summary>Moves the extreme edges of a display line's words to the line box chosen by <see cref="BoxRule"/>; the four numbers are the detector's line box.</summary>
    internal static void ApplyBoxRule(List<OcrWord> words, int left, int top, int right, int bottom)
    {
        if (BoxRule <= 0 || words.Count == 0)
        {
            return;
        }

        OcrBox u = words[0].Box;
        foreach (OcrWord w in words)
        {
            u = OcrBox.Union(u, w.Box);
        }

        double l, t, r, b;
        switch (BoxRule)
        {
            case 1: (l, t, r, b) = (left, top, right, bottom); break;
            case 2: (l, t, r, b) = (Math.Min(u.Left, left), Math.Min(u.Top, top), Math.Max(u.Right, right), Math.Max(u.Bottom, bottom)); break;
            default: (l, t, r, b) = (Mix(u.Left, left), Mix(u.Top, top), Mix(u.Right, right), Mix(u.Bottom, bottom)); break;
        }

        for (int i = 0; i < words.Count; i++)
        {
            OcrBox x = words[i].Box;
            double nl = x.Left == u.Left ? l : x.Left, nr = x.Right == u.Right ? r : x.Right;
            double nt = x.Top == u.Top ? t : x.Top, nb = x.Bottom == u.Bottom ? b : x.Bottom;
            if (BoxRule == 1)
            {
                nt = t;
                nb = b;
            }

            words[i] = words[i] with { Box = new OcrBox(nl, nt, nr, nb) };
        }
    }

    /// <summary>
    /// Default 12; 0: off. A page with at least this many one-character lines below <see cref="JunkSingleBelow"/> raw confidence (grain of a photo read as text: the lines of a device
    /// photo on which no display window was found are mostly such marks) drops its stray marks and its digit-free printed labels like a display region does. Document
    /// pages carry a handful of such marks at most.
    /// </summary>
    internal static int SpeckPageMin = 12;

    /// <summary>
    /// Default 20; 0 or less: every page goes through the display stages. A page that the ordinary reader (the page detector alone, with its angle search) reads with at least this
    /// many confidently read words, or with at least <see cref="DocumentAllWords"/> words of any confidence, or with at least <see cref="DocumentNumberWords"/> confidently read words
    /// of which <see cref="DocumentNumberShare"/> hold a digit, is a document, and is not looked at for device displays: a photographed receipt holds a phone clock or a price tag that
    /// the finder takes for a display, and reading it as one costs the receipt's own text. A photo of a device holds a handful of confident words and few words in all, and the
    /// printed text around a readout has hardly any digits. Picked on receipt photos set apart from the ones the page tests use.
    /// </summary>
    internal static int DocumentWords = 20;

    /// <summary>See <see cref="DocumentWords"/>: words of any confidence that make a page a document.</summary>
    internal static int DocumentAllWords = 40;

    /// <summary>See <see cref="DocumentWords"/>: confident words that make a page a document when enough of the words that are read at half confidence or more hold a digit.</summary>
    internal static int DocumentNumberWords = 15;

    /// <summary>See <see cref="DocumentWords"/>: the share of the words of at least 0.5 confidence that hold a digit.</summary>
    internal static double DocumentNumberShare = 0.2;

    /// <summary>
    /// Default 0.3; 0 or less: every reading of the display stages is kept. A page the display stages read is kept only when a line inside one of its display regions holds a word with a digit
    /// whose raw confidence is at least this; otherwise the ordinary reading of the page stands, so a picture with no display on it is read as it is without the stages. Picked by leaving one
    /// photo source out of the pool: 0.001 and 0.3 give the same pooled result on held-out sources, 0.6 and above lose real readouts.
    /// </summary>
    internal static double ReadoutMinConfidence = 0.3;

    /// <summary>Whether a reading made with the display stages holds a confidently read readout (see <see cref="ReadoutMinConfidence"/>).</summary>
    internal static bool HasReadout(OcrPage page) => ReadoutWindowShare(page) >= 0;

    /// <summary>
    /// Default 0.10; 0 or less: no test. A page the display stages read is kept only when the display is the subject of the picture: the largest display window that holds a readout
    /// (see <see cref="ReadoutMinConfidence"/>) covers at least this share of the page. A picture that merely has a display in it (a clock on a wall, a meter in a street)
    /// is read as ordinary text, as it is without the display stages. Picked by leaving one photo source out of the real display pool and sorting its photos into those whose
    /// readouts cover at least 5% of the frame (by the photo's truth, before any reading) and the rest. Missing a display that is the subject counted three times a kept
    /// incidental one, so a real readout is lost less often than a wall clock is read; every held-out source gave 0.10 to 0.12.
    /// </summary>
    internal static double SubjectMinShare = 0.10;

    /// <summary>
    /// Default 0.02 and 0.13; 0 or less: off. A window that covers less than <see cref="SubjectMinShare"/> of the frame is still the subject when the picture is a camera photo
    /// of a device taken to read it: the window is at least this share of the frame and its shorter side is at least <see cref="DeliberateMinSide"/> of the frame's shorter side (a display
    /// that is more than a speck in the frame, whatever the resolution), and nothing
    /// else crowds the frame (see <see cref="PlainMaxBusy"/>). A 12-megapixel photo of a thermometer on a table has its display at three to five percent of the frame.
    /// </summary>
    internal static double DeliberateMinShare = 0.02;

    /// <summary>See <see cref="DeliberateMinShare"/>: the shorter side of the window as a share of the frame's shorter side.</summary>
    internal static double DeliberateMinSide = 0.13;

    /// <summary>
    /// Default 0.06. The share of 8 by 8 blocks of the picture, seen at 256 pixels on the long side and outside the window and a margin of its own size around it, whose mean gradient
    /// exceeds 16 grey levels. A device on a plain table keeps it under this; a street, a room or a screenful of print is far above it.
    /// </summary>
    internal static double PlainMaxBusy = 0.06;

    /// <summary>Whether the display of a reading made with the display stages is the subject of the picture (see <see cref="SubjectMinShare"/>); <paramref name="plain"/> judges the surround of a small window (see <see cref="PlainMaxBusy"/>).</summary>
    internal static bool IsSubject(OcrPage page, Func<OcrRegion, bool>? plain = null)
    {
        double share = ReadoutWindowShare(page, out OcrRegion? window);
        if (share < 0)
        {
            return false;
        }

        if (SubjectMinShare <= 0 || share >= SubjectMinShare)
        {
            return true;
        }

        return plain is not null && window is not null && DeliberateMinShare > 0 && share >= DeliberateMinShare
            && Math.Min(window.Box.Right - window.Box.Left, window.Box.Bottom - window.Box.Top) >= DeliberateMinSide * Math.Min(page.Width, page.Height) && plain(window);
    }

    /// <summary>
    /// The share of the page that the largest display window holding a confidently read readout covers, or -1 when no window holds one (see <see cref="ReadoutMinConfidence"/>).
    /// With <see cref="ReadoutMinConfidence"/> off every reading counts as holding a readout and the share is that of the largest window.
    /// </summary>
    internal static double ReadoutWindowShare(OcrPage page) => ReadoutWindowShare(page, out _);

    internal static double ReadoutWindowShare(OcrPage page, out OcrRegion? largest)
    {
        largest = null;
        double area = page.Width * page.Height;
        double best = -1;
        foreach (OcrRegion r in page.Regions)
        {
            if (r.Role != OcrRegionRole.Display)
            {
                continue;
            }

            if (ReadoutMinConfidence > 0 && !HoldsReadout(page, r))
            {
                continue;
            }

            double share = area > 0 ? (r.Box.Right - r.Box.Left) * (r.Box.Bottom - r.Box.Top) / area : 0;
            if (share > best)
            {
                best = share;
                largest = r;
            }
        }

        return ReadoutMinConfidence > 0 || best >= 0 ? best : 0;
    }

    private static bool HoldsReadout(OcrPage page, OcrRegion r)
    {
        foreach (OcrBlock b in page.Blocks)
        {
            foreach (OcrLine line in b.Lines)
            {
                double cx = (line.Box.Left + line.Box.Right) / 2, cy = (line.Box.Top + line.Box.Bottom) / 2;
                if (cx < r.Box.Left || cx > r.Box.Right || cy < r.Box.Top || cy > r.Box.Bottom)
                {
                    continue;
                }

                foreach (OcrWord w in line.Words)
                {
                    if (w.RawConfidence >= ReadoutMinConfidence && HasDigit(w.Text))
                    {
                        return true;
                    }
                }
            }
        }

        return false;
    }

    /// <summary>
    /// Default 65,536 (256 by 256 pixels at 200 dpi); 0 or less: no test. A picture with fewer pixels than this, counted at 200 dpi (a picture that declares another resolution is scaled to it),
    /// is a crop of a line or a field of a page, and is read as ordinary text without the display stages. To the window finder a crop of printed or handwritten digits next to a label looks
    /// like a window with a readout in it, and the display recognizer reads such text with high confidence, so the crop would be read with the display's glyphs and turned like a photo of a
    /// device. A photo of a device is not that small. Chosen to cover every field crop of a set of 698 form fields cut at 200 dpi (the largest is 54,720 pixels); the real display photos below it
    /// are a few tight crops of thermometer and blood-pressure readouts, which are read as ordinary text too.
    /// </summary>
    internal static double CropMaxPixels = 65536;

    /// <summary>Whether a picture of this size is a crop of a line or a field of a page (see <see cref="CropMaxPixels"/>); <paramref name="dpi"/> is the declared resolution, if any.</summary>
    internal static bool IsFieldCrop(int width, int height, double? dpi)
    {
        if (CropMaxPixels <= 0)
        {
            return false;
        }

        double scale = dpi is > 0 ? 200.0 / dpi.Value : 1.0;
        return (double)width * height * scale * scale < CropMaxPixels;
    }

    /// <summary>Whether the ordinary reading of a page is a document's (see <see cref="DocumentWords"/>).</summary>
    internal static bool ReadsAsDocument(OcrPage ordinary)
    {
        if (DocumentWords <= 0)
        {
            return false;
        }

        int confident = 0, all = 0, half = 0, withDigit = 0;
        foreach (OcrWord w in ordinary.Words)
        {
            if (w.FromTile)
            {
                continue;
            }

            all++;
            if (w.Confidence >= PageAngleSearch.ConfidentWord)
            {
                confident++;
            }

            if (w.Confidence >= 0.5f)
            {
                half++;
                if (HasDigit(w.Text))
                {
                    withDigit++;
                }
            }
        }

        return confident >= DocumentWords
            || (DocumentAllWords > 0 && all >= DocumentAllWords)
            || (DocumentNumberWords > 0 && confident >= DocumentNumberWords && half > 0 && withDigit >= DocumentNumberShare * half);
    }

    private static bool HasDigit(string text)
    {
        foreach (char c in text)
        {
            if (c is >= '0' and <= '9')
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>Whether a line of <paramref name="chars"/> characters with this length-weighted raw confidence sum is a stray one-character mark.</summary>
    internal static bool IsStrayMark(int chars, double rawSum) => chars == 1 && rawSum < JunkSingleBelow;

    /// <summary>Whether the page's non-table lines hold at least <see cref="SpeckPageMin"/> stray one-character lines.</summary>
    internal static bool IsSpeckPage(List<OrderBlock> plan, List<OrderStrip> strips)
    {
        if (SpeckPageMin <= 0 || JunkSingleBelow < 0)
        {
            return false;
        }

        int specks = 0;
        foreach (OrderBlock block in plan)
        {
            if (block.IsTable || block.Cells is not null)
            {
                continue;
            }

            foreach (OrderLine ol in block.Lines)
            {
                int chars = 0;
                double raw = 0;
                foreach (OrderFragment frag in ol.Fragments)
                {
                    for (int k = 0; k < frag.WordCount && chars <= 1; k++)
                    {
                        OcrWord w = strips[frag.Strip].Words[frag.WordStart + k];
                        chars += w.Text.Length;
                        raw += w.RawConfidence * w.Text.Length;
                    }
                }

                if (IsStrayMark(chars, raw) && ++specks >= SpeckPageMin)
                {
                    return true;
                }
            }
        }

        return false;
    }

    /// <summary>
    /// A line that only the tile re-read of a big display window found (<see cref="Detection.DisplayRefiningDetector.TileMinSide"/>) is kept when the display recognizer's raw confidence
    /// (the mean over its characters of the largest probability of their runs, not the reporting curve) is at least this value and the reading has <see cref="TileMinDigits"/> digits.
    /// </summary>
    internal static double TileMinConfidence = 0.95;

    /// <summary>See <see cref="TileMinConfidence"/>.</summary>
    internal static int TileMinDigits = 1;

    /// <summary>Whether a tile candidate's reading looks like a readout (see <see cref="TileMinConfidence"/>).</summary>
    internal static bool KeepsTileLine(LineWords read)
    {
        if (read.RawConfidence < (float)TileMinConfidence)
        {
            return false;
        }

        int digits = 0;
        foreach (System.Text.Rune r in read.Text.EnumerateRunes())
        {
            digits += System.Text.Rune.IsDigit(r) ? 1 : 0;
        }

        return digits >= TileMinDigits;
    }

    /// <summary>Whether the display recognizer's reading should give way to the ordinary recognizer's.</summary>
    internal static bool Replace(LineWords display, LineWords ordinary)
    {
        if (Floor < 0 || ordinary.Words.Count == 0)
        {
            return false;
        }

        if (display.Words.Count == 0)
        {
            return true;
        }

        float best = 0;
        foreach (RecognizedWord w in display.Words)
        {
            best = Math.Max(best, w.Confidence);
        }

        return best < Floor;
    }

    /// <summary>
    /// Negative: off. Default 0.7: a display line of at most one character whose confidence (the characters' raw confidences, length-weighted over the words) is below this
    /// value is dropped: a stray mark of the device's housing or glare read as a symbol.
    /// </summary>
    internal static double JunkSingleBelow = 0.7;

    /// <summary>0: off. Default 4: a display line with no digit and at least this many characters is dropped: printed labels and legends around the readout, not the readout.</summary>
    internal static int JunkLabelChars = 4;

    /// <summary>
    /// Whether a line of a page with a display region is a stray mark or a printed label rather than a readout (see <see cref="JunkSingleBelow"/>, <see cref="JunkLabelChars"/>).
    /// A stray mark is judged anywhere on the page; a printed label only when the line lies inside a display region, so text elsewhere on the photo
    /// (a brand, a caption, a document beside the device) stays.
    /// </summary>
    internal static bool IsJunk(OcrLine line, bool insideRegion)
    {
        if (JunkSingleBelow < 0 && JunkLabelChars <= 0)
        {
            return false;
        }

        int chars = 0, digits = 0, length = 0;
        double raw = 0;
        foreach (OcrWord w in line.Words)
        {
            foreach (System.Text.Rune r in w.Text.EnumerateRunes())
            {
                chars++;
                digits += System.Text.Rune.IsDigit(r) ? 1 : 0;
            }

            raw += w.RawConfidence * w.Text.Length;
            length += w.Text.Length;
        }

        raw = length == 0 ? 0 : raw / length;
        return (JunkSingleBelow >= 0 && chars <= 1 && raw < JunkSingleBelow) || (insideRegion && JunkLabelChars > 0 && digits == 0 && chars >= JunkLabelChars);
    }

    /// <summary>True (default): a photo read with the display stages also returns the printed legends beside its readouts (see <see cref="AddLegends"/>).</summary>
    internal static bool KeepLegends = true;

    /// <summary>
    /// Default 0.85: the raw confidence a printed legend needs (the length-weighted mean of its characters'); 0 or less: no legends. See <see cref="AddLegends"/>.
    /// </summary>
    internal static double LegendRaw = 0.85;

    /// <summary>Default 0.6: the share of a legend's characters that are letters.</summary>
    internal static double LegendLetterShare = 0.6;

    /// <summary>Default 0.7: a legend is at most this share of the height of the tallest readout line (a brand or a model name printed large is not a legend).</summary>
    internal static double LegendMaxHeight = 0.7;

    /// <summary>Default 0.5: a legend is not added when this share of it lies under a readout line of the display reading, unless that line's box is more than <see cref="LegendReadoutArea"/> times its own area.</summary>
    internal static double LegendOverlap = 0.5;

    /// <summary>
    /// Default 6. A readout line's box is loose (it is the detector's box grown to the ink that was read) and can hold a small legend printed on the glass between the digits; a legend whose
    /// box is that many times smaller than the readout's is a different object, not a second reading of the readout.
    /// </summary>
    internal static double LegendReadoutArea = 6;

    /// <summary>
    /// Default 0.25. Printed legends sit on the bezel or beside the glass as often as on it: a legend within this share of the display window's size outside it counts as beside the display.
    /// </summary>
    internal static double LegendMargin = 0.25;

    /// <summary>
    /// A device's printed legends (units, labels, mode names such as <c>mmol/L</c>, <c>Time</c> or <c>KETONE</c>) are text, not readouts: the display recognizer reads letters into grain and edges,
    /// so the display stages drop the page's lines inside a window. When the reading with the display stages stands, the ordinary reading of the same picture has them, read well: this adds
    /// each of its lines that lies inside a display region, has no digit, at least three characters, mostly letters and a high raw confidence, and that lies over no line of the display
    /// reading. The readouts are the display reading's, untouched; the legends are appended as blocks of their own. Boxes of both readings are in the picture's own pixels, so the readings may differ in the turn and skew they chose.
    /// </summary>
    internal static OcrPage AddLegends(OcrPage ordinary, OcrPage displays)
    {
        if (!KeepLegends || LegendRaw <= 0 || ordinary.Width != displays.Width || ordinary.Height != displays.Height)
        {
            return displays;
        }

        var regions = new List<OcrBox>();
        foreach (OcrRegion r in displays.Regions)
        {
            if (r.Role == OcrRegionRole.Display)
            {
                regions.Add(r.Box);
            }
        }

        if (regions.Count == 0)
        {
            return displays;
        }

        // Lines of the display reading that hold a digit are readouts and stand; a digit-free line (a printed label the display recognizer made something of) may be replaced by the
        // ordinary reading of the same ink.
        var taken = new List<OcrBox>();
        var replaceable = new List<OcrLine>();
        double tallest = 0;
        foreach (OcrBlock b in displays.Blocks)
        {
            foreach (OcrLine l in b.Lines)
            {
                if (HasDigit(l.Text))
                {
                    tallest = Math.Max(tallest, l.Box.Bottom - l.Box.Top);
                    taken.Add(l.Box);
                }
                else
                {
                    replaceable.Add(l);
                }
            }
        }

        if (tallest <= 0)
        {
            return displays;
        }

        List<OcrBlock>? added = null;
        List<OcrLine>? replaced = null;
        foreach (OcrBlock b in ordinary.Blocks)
        {
            if (b.IsTable)
            {
                continue;
            }

            foreach (OcrLine line in b.Lines)
            {
                if (line.Box.Bottom - line.Box.Top > LegendMaxHeight * tallest || !IsLegend(line) || !InAny(regions, line.Box) || OverlapsAny(taken, line.Box, true))
                {
                    continue;
                }

                foreach (OcrLine other in replaceable)
                {
                    if (OverlapsAny([other.Box], line.Box, false))
                    {
                        (replaced ??= []).Add(other);
                    }
                }

                (added ??= []).Add(b with { Lines = [line], Box = line.Box, Quad = null });
                taken.Add(line.Box);
            }
        }

        if (added is null)
        {
            return displays;
        }

        return new OcrPage(
            displays.Index, displays.Width, displays.Height, displays.UnitsPerInch, [.. WithoutLines(displays.Blocks, replaced), .. added], displays.Regions, displays.Tables, displays.KeyValues, displays.Diagnostics, displays.ToPdf,
            displays.Orientation, displays.SkewDegrees, displays.VerticalUnitsPerInch);
    }

    private static List<OcrBlock> WithoutLines(IReadOnlyList<OcrBlock> blocks, List<OcrLine>? removed)
    {
        var result = new List<OcrBlock>(blocks.Count);
        foreach (OcrBlock b in blocks)
        {
            if (removed is null || !b.Lines.Any(l => removed.Exists(r => ReferenceEquals(r, l))))
            {
                result.Add(b);
                continue;
            }

            OcrLine[] rest = [.. b.Lines.Where(l => !removed.Exists(r => ReferenceEquals(r, l)))];
            if (rest.Length > 0)
            {
                OcrBox box = rest[0].Box;
                foreach (OcrLine l in rest)
                {
                    box = new OcrBox(Math.Min(box.Left, l.Box.Left), Math.Min(box.Top, l.Box.Top), Math.Max(box.Right, l.Box.Right), Math.Max(box.Bottom, l.Box.Bottom));
                }

                result.Add(b with { Lines = rest, Box = box, Quad = null });
            }
        }

        return result;
    }

    private static bool IsLegend(OcrLine line)
    {
        int chars = 0, letters = 0, length = 0;
        double raw = 0;
        foreach (OcrWord w in line.Words)
        {
            foreach (System.Text.Rune r in w.Text.EnumerateRunes())
            {
                if (System.Text.Rune.IsDigit(r))
                {
                    return false;
                }

                chars++;
                letters += System.Text.Rune.IsLetter(r) ? 1 : 0;
            }

            raw += w.RawConfidence * w.Text.Length;
            length += w.Text.Length;
        }

        return chars >= 3 && length > 0 && raw / length >= LegendRaw && letters >= LegendLetterShare * chars;
    }

    private static bool InAny(List<OcrBox> regions, OcrBox box)
    {
        double cx = (box.Left + box.Right) / 2, cy = (box.Top + box.Bottom) / 2;
        foreach (OcrBox r in regions)
        {
            double mx = LegendMargin * (r.Right - r.Left), my = LegendMargin * (r.Bottom - r.Top);
            if (cx >= r.Left - mx && cx <= r.Right + mx && cy >= r.Top - my && cy <= r.Bottom + my)
            {
                return true;
            }
        }

        return false;
    }

    private static bool OverlapsAny(IReadOnlyList<OcrBox> taken, OcrBox box, bool readouts)
    {
        double area = Math.Max(1e-9, (box.Right - box.Left) * (box.Bottom - box.Top));
        foreach (OcrBox t in taken)
        {
            double iw = Math.Min(box.Right, t.Right) - Math.Max(box.Left, t.Left), ih = Math.Min(box.Bottom, t.Bottom) - Math.Max(box.Top, t.Top);
            double tArea = Math.Max(1e-9, (t.Right - t.Left) * (t.Bottom - t.Top));
            if (readouts && tArea > LegendReadoutArea * area)
            {
                continue;
            }

            if (iw > 0 && ih > 0 && iw * ih >= LegendOverlap * Math.Min(area, tArea))
            {
                return true;
            }
        }

        return false;
    }
}
