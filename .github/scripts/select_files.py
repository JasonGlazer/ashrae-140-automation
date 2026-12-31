"""
Select the files that the file_processing workflow needs to work on.

Usage: python3 .github/scripts/select_files.py process|render

The changed files (added, modified, or deleted) are read from the CHANGED_FILES environment variable, separated by
white space. The selected files are printed one per line.

process: spreadsheets to turn into processed JSON files
    - spreadsheets that changed
    - spreadsheets of processed files that were deleted
    - all spreadsheets of the tested program, when the code changed
render: processed JSON files to turn into tables and figures
    - processed files that changed
    - processed files of rendered tables and figures that were deleted
    - all processed files of the tested program, when the code changed
"""
import os
import pathlib
import re
import sys

# changes to these can change any of the results
CODE_FILES = re.compile(
    r'src/.*\.py|requirements\.txt|\.github/workflows/file_processing\.yml|\.github/scripts/select_files\.py')
RENDERED_FILES = re.compile(r'rendered/images/([^/]+/[^/]+)/(?:images/std140|section)_(ce_a|ce_b|he|tf)[_.].*')


def has_graphics(file):
    # no tables or figures exist yet for the ground coupled (GC) tests
    return '_gc_' not in file.name.lower()


def processed_path(input_file):
    """ Get the path that InputProcessor writes to, which is always lower case """
    program, version = input_file.parts[-3:-1]
    return pathlib.Path('processed', program.lower(), version.lower(), input_file.stem.lower() + '.json')


def select_inputs(changed, code_changed):
    selected = {f for f in changed if f.parts[0] == 'input' and f.suffix.lower().startswith('.xls') and f.is_file()}
    if code_changed:
        selected.update(f for f in pathlib.Path('input/Test').glob('*/*.xlsx') if has_graphics(f))
    deleted = {f for f in changed if f.parts[0] == 'processed' and not f.is_file()}
    selected.update(f for f in pathlib.Path('input').glob('*/*/*.xlsx') if processed_path(f) in deleted)
    return selected


def select_processed(changed, code_changed):
    selected = {f for f in changed if f.parts[0] == 'processed' and f.suffix == '.json'}
    if code_changed:
        selected.update(f for f in pathlib.Path('processed/test').glob('*/*.json') if has_graphics(f))
    for f in changed:
        rendered = RENDERED_FILES.fullmatch(f.as_posix())
        if rendered and not f.is_file():
            program_version, section = rendered.groups()
            selected.add(pathlib.Path('processed', program_version, 'std140_' + section + '_output.json'))
    return {f for f in selected if f.is_file()}


if __name__ == '__main__':
    select = {'process': select_inputs, 'render': select_processed}[sys.argv[1]]
    changed_files = {pathlib.Path(f) for f in os.environ['CHANGED_FILES'].split()}
    code_files_changed = any(CODE_FILES.fullmatch(f.as_posix()) for f in changed_files)
    for selected_file in sorted(select(changed_files, code_files_changed)):
        print(selected_file.as_posix())
