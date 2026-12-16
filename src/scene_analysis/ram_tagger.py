import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from PIL import Image


class RAMTagger:
    """
    RAM++ image-level semantic tagger.

    RAM++ runs inside the isolated RAMPlusCondaEnv environment
    because its dependencies are intentionally separated from
    the main GridBasedIG environment.

    Main application:
        GridBasedIGVenv
              |
              v
        RAMTagger subprocess adapter
              |
              v
        RAMPlusCondaEnv
              |
              v
            RAM++

    Output:
        List[str] of image-level semantic tags.
    """

    def __init__(self):

        self.project_dir = (
            Path(__file__).resolve().parents[2]
        )

        # --------------------------------------------------
        # Environment
        # --------------------------------------------------

        env_file = (
            self.project_dir / ".env"
        )

        load_dotenv(env_file)

        # --------------------------------------------------
        # RAM++ Python executable
        # --------------------------------------------------

        self.ram_python = Path(
            os.getenv(
                "RAM_PYTHON",
                str(
                    self.project_dir
                    / "RAMPlusCondaEnv"
                    / "python.exe"
                ),
            )
        )

        # The actual environment is currently located at:
        #
        # D:\GridBasedIG\RAMPlusCondaEnv
        #
        # If RAM_PYTHON is not specified, try that location.

        if not self.ram_python.exists():

            # Also support the explicit path from the
            # current project setup.

            fallback = Path(
                r"D:\GridBasedIG\RAMPlusCondaEnv\python.exe"
            )

            if fallback.exists():
                self.ram_python = fallback

        if not self.ram_python.exists():
            raise FileNotFoundError(
                "RAM++ Python executable not found.\n"
                f"Expected: {self.ram_python}\n\n"
                "Add this to .env:\n"
                "RAM_PYTHON="
                r"D:\GridBasedIG\RAMPlusCondaEnv\python.exe"
            )

        # --------------------------------------------------
        # RAM++ worker
        # --------------------------------------------------

        self.worker_script = (
            Path(__file__).resolve().parent
            / "ram_worker.py"
        )

        if not self.worker_script.exists():
            raise FileNotFoundError(
                "RAM++ worker script not found:\n"
                f"{self.worker_script}"
            )

        self.loaded = False

    # ==================================================
    # LOAD
    # ==================================================

    def load(self):

        if self.loaded:
            return

        print("=" * 60)
        print("RAM++ SUBPROCESS ADAPTER")
        print("=" * 60)

        print(
            f"Python: {self.ram_python}"
        )

        print(
            f"Worker: {self.worker_script}"
        )

        # We do not load the RAM++ model here.
        #
        # The model lives in the isolated RAMPlusCondaEnv
        # process and is loaded by ram_worker.py.

        self.loaded = True

        print(
            "RAM++ adapter ready."
        )

    # ==================================================
    # TAG IMAGE
    # ==================================================

    def tag(
        self,
        image: Image.Image,
    ) -> List[str]:

        if not self.loaded:
            self.load()

        image = image.convert("RGB")

        # --------------------------------------------------
        # Temporary image
        # --------------------------------------------------

        temp_dir = Path(
            tempfile.mkdtemp(
                prefix="gridbasedig_ram_"
            )
        )

        image_path = (
            temp_dir / "input.png"
        )

        output_path = (
            temp_dir / "ram_result.json"
        )

        try:

            image.save(
                image_path
            )

            # --------------------------------------------------
            # RAM++ subprocess
            # --------------------------------------------------

            command = [
                str(self.ram_python),
                str(self.worker_script),
                "--image",
                str(image_path),
                "--output",
                str(output_path),
            ]

            print()
            print(
                "Running RAM++ in isolated environment..."
            )

            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                cwd=str(self.project_dir),
            )

            # --------------------------------------------------
            # Display RAM++ output
            # --------------------------------------------------

            if result.stdout:
                print(
                    result.stdout
                )

            if result.returncode != 0:

                print(
                    "RAM++ process failed."
                )

                if result.stderr:
                    print(
                        result.stderr
                    )

                raise RuntimeError(
                    "RAM++ subprocess failed "
                    f"with exit code "
                    f"{result.returncode}"
                )

            # --------------------------------------------------
            # Read result
            # --------------------------------------------------

            if not output_path.exists():
                raise RuntimeError(
                    "RAM++ completed but did not "
                    "produce the expected result file:\n"
                    f"{output_path}"
                )

            with open(
                output_path,
                "r",
                encoding="utf-8",
            ) as file:

                data = json.load(file)

            tags = data.get(
                "tags",
                [],
            )

            tags = [
                str(tag).strip()
                for tag in tags
                if str(tag).strip()
            ]

            # Preserve order while removing duplicates.
            tags = list(
                dict.fromkeys(tags)
            )

            print()
            print(
                "RAM++ semantic tags:"
            )

            for tag in tags:
                print(
                    f" - {tag}"
                )

            return tags

        finally:

            # --------------------------------------------------
            # Cleanup temporary files
            # --------------------------------------------------

            try:

                if image_path.exists():
                    image_path.unlink()

                if output_path.exists():
                    output_path.unlink()

                if temp_dir.exists():
                    temp_dir.rmdir()

            except Exception:
                pass

    # ==================================================
    # UNLOAD
    # ==================================================

    def unload(self):

        # RAM++ itself runs as a subprocess, so there is no
        # persistent model inside the main GridBasedIG process.

        self.loaded = False

        print(
            "RAM++ adapter released."
        )