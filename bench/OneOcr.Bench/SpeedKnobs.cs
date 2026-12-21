using System.Runtime.CompilerServices;
using OneOcr;

namespace OneOcr.Bench;

/// <summary>Sets the display-stage speed options of the engine from the environment, for timing and accuracy runs of the bench only.</summary>
internal static class SpeedKnobs
{
    [ModuleInitializer]
    internal static void Apply()
    {
        if (Environment.GetEnvironmentVariable("ONEOCR_DISPLAY_TILT_SEARCH") == "1")
        {
            OcrEngine.DisplayTiltSearch = true;
        }
    }
}
