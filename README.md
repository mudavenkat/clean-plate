# Clean Plate

Finds and removes watermarks, logos, labels and timestamps in a video, in the browser.
Videos are processed on your computer and are not uploaded.

## Run it

1. Unzip the folder.
2. Double-click `index.html`. It opens in your browser (use Chrome or Edge).

Keep all the files in the same folder. Nothing needs to be installed.

## Run it on a local server (optional)

With Python installed, open a terminal in this folder and run:

    python -m http.server 8000

Then open http://localhost:8000 in Chrome. Press Ctrl+C in the terminal to stop it.

## Files

- `index.html`: the page, its styles and the controls
- `engine.js`: rebuilding the background, export and resizing
- `detect.js`: finding watermarks and labels automatically
- `mediabunny.min.js`: reads and writes video files (Mediabunny 1.66.6, MPL-2.0)
- `ort.wasm.min.js`, `ort-wasm.js`: runs the text model (ONNX Runtime Web 1.17.3, MIT)
- `text-model.js`: the text model (PP-OCRv3 detection by PaddleOCR, Apache-2.0)

Use it on videos you own or have permission to edit.
