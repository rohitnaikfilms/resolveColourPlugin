# Dreamy Mist Plugin

This plugin creates a dreamy mist effect by blurring highlights and blending them back into the image. It is an OpenFX plugin compatible with DaVinci Resolve.

## Building

### macOS (Apple Silicon)

1.  Open `DreamyMistPlugin.xcodeproj` in Xcode.
2.  Select the `DreamyMistPlugin` target.
3.  Select the **Any Mac (Apple Silicon, Intel)** or **My Mac** destination.
4.  Build the project (Cmd+B).

Alternatively, you can use the provided `Makefile` via command line if configured for your environment, but the Xcode project is recommended for macOS.

## Installation

After a successful build, a bundle named `DreamyMistPlugin.ofx.bundle` will be generated in the build output directory (e.g., inside `DerivedData` or the project's `build` folder).

1.  Locate the `DreamyMistPlugin.ofx.bundle`.
2.  Copy this bundle to the system's OpenFX plugins directory:

    ```bash
    sudo cp -r /path/to/build/DreamyMistPlugin.ofx.bundle /Library/OFX/Plugins/
    ```

    *Note: You may need to create the `/Library/OFX/Plugins/` directory if it does not exist.*

## Usage in DaVinci Resolve

1.  Restart DaVinci Resolve.
2.  Go to the **Color** page.
3.  Open the **Effects Library**.
4.  Scroll down to the **OpenFX** section.
5.  Look for the **OpenFX Sample** group (or search for "Dreamy Mist").
6.  Drag and drop the **Dreamy Mist** effect onto a node in your node tree.

### Controls

*   **Threshold**: Determines the luma level above which the mist effect is applied (affects highlights).
*   **Strength**: Controls the intensity of the mist blend.
*   **Blur Size**: Adjusts the radius of the blur applied to the highlights.
