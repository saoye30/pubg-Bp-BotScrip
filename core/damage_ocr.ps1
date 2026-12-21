# Windows PowerShell 5.1, local WinRT OCR. Int32 LE length + PNG on stdin; one UTF-8 JSON line per reply.
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$asTask = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.IsGenericMethod -and $_.GetParameters().Count -eq 1 -and
    $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
} | Select-Object -First 1
function Await($operation, [type]$type) {
    $task = $asTask.MakeGenericMethod($type).Invoke($null, @($operation))
    $task.GetAwaiter().GetResult()
}
$ocr = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]
$lang = $ocr::AvailableRecognizerLanguages | Where-Object LanguageTag -like 'zh-Hans*' | Select-Object -First 1
if (-not $lang) { throw 'Missing zh-Hans OCR language pack' }
$engine = $ocr::TryCreateFromLanguage($lang)
$english = $ocr::AvailableRecognizerLanguages | Where-Object LanguageTag -like 'en-*' | Select-Object -First 1
$enEngine = if ($english) { $ocr::TryCreateFromLanguage($english) }
$decoderType = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$bitmapType = [Windows.Graphics.Imaging.SoftwareBitmap, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
function ReadWords($recognizer, $bitmap) {
    $result = Await ($recognizer.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult, Windows.Foundation, ContentType=WindowsRuntime])
    $script:angle = [double]$result.TextAngle
    foreach ($line in $result.Lines) {
        foreach ($word in $line.Words) {
            $r = $word.BoundingRect
            ,@($word.Text, $r.X, $r.Y, $r.Width, $r.Height)
        }
    }
}
function ReadFrame([byte[]]$png) {
    $stream = [System.IO.WindowsRuntimeStreamExtensions]::AsRandomAccessStream([IO.MemoryStream]::new($png))
    $bitmap = $null
    try {
        $decoder = Await ($decoderType::CreateAsync($stream)) $decoderType
        $bitmap = Await ($decoder.GetSoftwareBitmapAsync()) $bitmapType
        $zh = @(ReadWords $engine $bitmap)
        $zhAngle = $angle
        $en = @()
        $enAngle = 0
        if ($enEngine) {
            $en = @(ReadWords $enEngine $bitmap)
            $enAngle = $angle
        }
        ConvertTo-Json -InputObject @{zh=$zh; en=$en; zhAngle=$zhAngle; enAngle=$enAngle} -Compress -Depth 4
    } finally {
        if ($bitmap) { $bitmap.Dispose() }
        $stream.Dispose()
    }
}

$reader = [IO.BinaryReader]::new([Console]::OpenStandardInput())
while ($true) {
    try { $size = $reader.ReadInt32() } catch [IO.EndOfStreamException] { break }
    if ($size -le 0 -or $size -gt 64MB) { throw 'Invalid PNG length' }
    $png = $reader.ReadBytes($size)
    if ($png.Length -ne $size) { break }
    [Console]::WriteLine((ReadFrame $png))
    $png = $null
}
