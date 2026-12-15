import re
from typing import List

import crunch.utils
from crunch.external import humanfriendly
from crunch.unstructured import File
from crunch.unstructured.utils import find_file_by_path


class ParticipantVisibleError(Exception):
    """Custom exception for errors related to participant visibility."""
    pass


SPOOL_PREFIX = "prediction_images.tar.spool-"  # see `PredictionWriter` in runner.py

tracer = crunch.utils.Tracer()


def check(
    submission_files: List[File],
    model_files: List[File],
):
    with tracer.log("Finding leftover files"):
        for file in submission_files:
            directory_name = next((part for part in file.path.split("/") if part.startswith(SPOOL_PREFIX)), None)

            if directory_name is not None:
                raise ParticipantVisibleError(f"`{directory_name}` contains the temporary files of an interrupted run, please delete this directory.")

    with tracer.log("Finding report file"):
        report_md_file_path = "Method description.md"
        report_md_file = find_file_by_path(submission_files, report_md_file_path)

        report_md_file_named_with_dash = find_file_by_path(submission_files, report_md_file_path.replace(" ", "-"))
        report_md_file_named_with_underscore = find_file_by_path(submission_files, report_md_file_path.replace(" ", "_"))
        alternative_report_md_file = report_md_file_named_with_dash or report_md_file_named_with_underscore

        if report_md_file is None:
            is_in_model_files = find_file_by_path(model_files, report_md_file_path)

            if is_in_model_files:
                message = f"Missing `{report_md_file_path}` file in the submission, it must not be included in the model files."
            elif alternative_report_md_file is not None:
                message = f"Missing `{report_md_file_path}` file (with a space), but found `{alternative_report_md_file.path}`. Please rename it to `{report_md_file_path}`."
            else:
                message = f"Missing `{report_md_file_path}` file."

            raise ParticipantVisibleError(message)

        report_md_file_path = report_md_file.path

    with tracer.log("Checking file size"):
        max_size = 4 * 1024 * 1024
        size = report_md_file.size

        if size > max_size:
            max_size = humanfriendly.format_size(max_size)
            size = humanfriendly.format_size(size)

            raise ParticipantVisibleError(f"`{report_md_file_path}` is too big, maximum is {max_size} but file is {size}.")

    with tracer.log("Getting content"):
        content = report_md_file.text

        if content is None:
            raise ParticipantVisibleError(f"`{report_md_file_path}` is not being detected as a regular text file.")

        # Windows line ending is breaking on the server?
        content = content.replace("\r", "")

    with tracer.log("Ensure only ASCII"):
        equivalences = {
            "“": '"',
            "”": '"',
            "‘": "'",
            "’": "'",
        }

        for non_ascii, ascii_equivalent in equivalences.items():
            content = content.replace(non_ascii, ascii_equivalent)

        if not content.isascii():
            raise ParticipantVisibleError(f"`{report_md_file_path}` must contain only ASCII characters.")

    with tracer.log("Remove all comments"):
        content = re.sub(r"<!--.+?-->", r"", content)

    with tracer.log("Finding sections"):
        sections = [
            "Method Description",
            "Rationale",
            "Data and Resources Used",
        ]

        for section in sections:
            matches = re.findall(
                r"^#+ *" + section + "$",
                content,
                flags=re.IGNORECASE | re.MULTILINE,
            )

            if len(matches) == 0:
                raise ParticipantVisibleError(f"`{report_md_file_path}` must contain a section titled `{section}`.")
            elif len(matches) > 1:
                raise ParticipantVisibleError(f"`{report_md_file_path}` must not contain multiple section titled `{section}`.")

    with tracer.log("Counting non blank lines"):
        sentence_count = 0
        for line in content.splitlines():

            for sentence in re.split(r"[\.!\?;:]", line):
                sentence = sentence.strip()

                if not sentence:
                    continue

                # TODO Should titles be skipped?
                sentence_count += 1

        print(f"sentence_count", sentence_count)

        minimum_line_count = 15
        if sentence_count < minimum_line_count:
            plural, be = "", "was"
            if sentence_count > 1:
                plural, be = "s", "were"

            raise ParticipantVisibleError(f"`{report_md_file_path}` must be longer than {minimum_line_count} lines, but only {sentence_count} non-blank line{plural} {be} found.")
