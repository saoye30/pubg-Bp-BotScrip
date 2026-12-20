# Windows PowerShell 5.1, local WinRT OCR. PNG on stdin; word boxes as UTF-8 JSON on stdout.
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
$stream = [Windows.Storage.Streams.InMemoryRandomAccessStream, Windows.Storage.Streams, ContentType=WindowsRuntime]::new()
$writer = [System.IO.WindowsRuntimeStreamExtensions]::AsStreamForWrite($stream)
[Console]::OpenStandardInput().CopyTo($writer)
$writer.Flush()
$stream.Seek(0)
$decoderType = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$decoder = Await ($decoderType::CreateAsync($stream)) $decoderType
$bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap, Windows.Graphics.Imaging, ContentType=WindowsRuntime])
function ReadWords($recognizer) {
    $result = Await ($recognizer.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult, Windows.Foundation, ContentType=WindowsRuntime])
    $script:angle = [double]$result.TextAngle
    foreach ($line in $result.Lines) {
        foreach ($word in $line.Words) {
            $r = $word.BoundingRect
            ,@($word.Text, $r.X, $r.Y, $r.Width, $r.Height)
        }
    }
}
$zh = @(ReadWords $engine)
$zhAngle = $angle
$en = @()
$english = $ocr::AvailableRecognizerLanguages | Where-Object LanguageTag -like 'en-*' | Select-Object -First 1
if ($english) {
    $en = @(ReadWords ($ocr::TryCreateFromLanguage($english)))
}
ConvertTo-Json -InputObject @{zh=$zh; en=$en; zhAngle=$zhAngle; enAngle=$angle} -Compress -Depth 4
