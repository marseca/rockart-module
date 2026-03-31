# android-sample

Native Android Java sample app that uses `RockenhancerModule.processPreviewNativeSync(...)` to call `nativeProcess` from the module.

## Features

- Take photo with camera
- Pick image from gallery
- Process image in `yxx` or `lxx` mode
- Preview input/output
- Save output image to gallery

## Build

From this folder:

```bash
./gradlew :app:assembleDebug
```

If `gradlew` is not present locally, run with your installed Gradle:

```bash
gradle :app:assembleDebug
```

## Notes

- Input and output are file paths (no base64).
- Processing is done in a background executor.
- Output is stored in cache first, then optionally exported to gallery.
