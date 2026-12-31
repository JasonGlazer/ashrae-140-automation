import argparse
import json
import logging
import re
import os
import sys
import pathlib
import inspect
import traceback
import matplotlib.pyplot as plt

root_directory = pathlib.Path(__file__).parent.parent.resolve()

if str(root_directory) not in sys.path:
    sys.path.append(str(root_directory))

# imports below the system path append operation above are necessary for github workflow
from input_processor import InputProcessor  # noqa: E402
from graphics_renderer import GraphicsRenderer  # noqa: E402
from custom_exceptions import ASHRAE140TypeError  # noqa: E402

# program-version of the base files that are used as comparisons for renderings and not rendered themselves
BASELINE_PROGRAMS = [
    'analytical-0',
    'basecalc-v1.0e',
    'bsimac-9.9.0.7.4',
    'cse-0.861.1',
    'dest-2.0.20190401',
    'doe21e-c133',
    'energyplus-1.0.2',
    'energyplus-9.0.1',
    'esp-r-13.3',
    'esp-r-hot3000-1.7',
    'fluent-6.1',
    'ght-2.02',
    'matlab-7.0.4.365-r14-sp2',
    'sunrel-gc-1.14.02',
    'trnsys-18.00.0001',
    'va114-2.20',
]


def is_baseline(processed_file):
    """
    Check if a processed file is one of the base files used as comparisons for renderings
    :param processed_file: pathlib.Path ending in <software-name>/<version>/<file name>
    :return: True if the file belongs to a baseline program
    """
    return '-'.join(processed_file.parts[-3:-1]) in BASELINE_PROGRAMS


def get_property(prop):
    """
    Get property value from __init__.py file in src directory
    :param prop: Property name
    :return: Return value for a given property
    """
    try:
        with open(os.path.join(os.path.dirname(__file__), '__init__.py')) as f:
            result = re.search(
                r'{}\s*=\s*[\'"]([^\'"]*)[\'"]'.format(prop),
                f.read())
            output = result.group(1)
    except AttributeError:
        output = '{} could not be found'.format(prop)
    return output


def build_parser():  # pragma: no cover
    """
    Build argument parser.
    """
    parser = argparse.ArgumentParser(
        prog='ASHRAE 140 Automation',
        description='Automated report generation of ASHRAE 140 Verification')
    parser.add_argument(
        '--logger_level',
        '-l',
        nargs='?',
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'],
        default='WARNING',
        help='Specify logger level')
    parser.add_argument(
        '--version',
        '-v',
        action='store_true',
        help='Display version information')
    parser.add_argument(
        '--write_logs',
        '-wl',
        action='store_true',
        help='Write logs to file')
    parser.add_argument(
        '--render_graphics',
        '-rg',
        nargs='+',
        help='Graphic name to render.')
    parser.add_argument(
        "--files",
        '-f',
        nargs='+',
        help='Path of input file to process.  Providing a directory will process all files within the target.')
    parser.add_argument(
        '--summary_file',
        '-s',
        help='Path of a JSON file to write with the number of expected and generated outputs.')
    return parser


def display_path(file):
    """ Get the path relative to the repository, if it is inside of it """
    try:
        return file.relative_to(root_directory).as_posix()
    except ValueError:
        return str(file)


def get_rendered_files(input_file):
    """ Get the modification times of the table and figure files that were rendered from a processed file """
    directory = root_directory.joinpath('rendered', 'images', *input_file.parts[-3:-1], 'images')
    return {i: i.stat().st_mtime_ns for i in directory.glob(input_file.stem + '-*') if i.suffix in ('.md', '.png')}


def create_images(input_file, args, logger_name):
    """
    Render the tables and figures of a processed file. A failure does not stop the remaining ones from being rendered.
    :return: dictionary with the number of expected and generated outputs and a list of the failures
    """
    failures = []
    render_functions = []
    written_files = set()
    try:
        gr = GraphicsRenderer(
            input_file,
            logger_level=args.logger_level,
            logger_name=logger_name)
        # get rendering functions from class.  If the 'render_graphics' option was provided then only
        # render the referenced graphic.  Otherwise, render all graphics
        if getattr(args, 'render_graphics'):
            render_function_names = ['_'.join(['render', i]) for i in getattr(args, 'render_graphics')]
            bad_function_names = [i for i in render_function_names if not hasattr(gr, i)]
            # print bad function references
            for bad_function_name in bad_function_names:
                gr.logger.warning('WARNING: Rendering function (%s) does not exist in GraphicsRenderer',
                                  bad_function_name)
            render_functions = [(i, getattr(gr, i)) for i in render_function_names if hasattr(gr, i)]
        else:
            render_functions = [
                (i, j) for i, j in
                inspect.getmembers(gr, predicate=inspect.ismethod)
                if i.startswith('render') and gr.section_type.lower().replace('-', '_') in i]
        for render_function_name, render_function in render_functions:
            files_before = get_rendered_files(input_file)
            try:
                render_function()
                new_files = dict(get_rendered_files(input_file).items() - files_before.items())
                if not new_files:
                    raise ASHRAE140TypeError('No table or figure file was written')
                written_files.update(new_files)
                gr.logger.info('%s rendered for %s', render_function_name, str(input_file))
            except Exception:
                traceback.print_exc()
                gr.logger.error('Error: failed to render %s for %s', render_function_name, str(input_file))
                failures.append('{} for {}'.format(render_function_name, display_path(input_file)))
            finally:
                plt.close('all')
    except ASHRAE140TypeError:
        print('failed to render images: {}'.format(str(input_file)))
        failures.append('all tables and figures for {}'.format(display_path(input_file)))
    return {
        'file': display_path(input_file),
        'expected': len(render_functions),
        'generated': len(render_functions) - len([i for i in failures if i.startswith('render_')]),
        'tables': len([i for i in written_files if i.suffix == '.md']),
        'charts': len([i for i in written_files if i.suffix == '.png']),
        'failures': failures}


def create_markdown(input_file):
    # get markdown file directory
    input_file_path_parts = input_file.parts
    folder_parts = input_file_path_parts[-3:-1]
    section = input_file_path_parts[-1].split('_')[1]
    if section == 'ce':  # for the CE since there is CE_a and CE_b add back the a or b
        section = section + '_' + input_file_path_parts[-1].split('_')[2]
    section_string = '_' + section + '_'

    # folder_name = '/'.join(str(input_file).split(str(root_directory))[1].split('processed')[1].split('/')[1:-1])
    # destination_directory = root_directory.joinpath('rendered', 'images', folder_name)
    # img_file_directory = destination_directory.joinpath('images')
    destination_directory = root_directory.joinpath('rendered', 'images', folder_parts[0], folder_parts[1])
    img_file_directory = destination_directory.joinpath('images')

    if img_file_directory.exists():
        if img_file_directory.is_dir():
            img_files = [i.name for i in img_file_directory.glob('*') if i.is_file() and i.suffix == '.png' and section_string in i.name]
            md_table_files = [i.name for i in img_file_directory.glob('*') if i.is_file() and i.suffix == '.md' and section_string in i.name]
        else:
            img_files = []
            md_table_files = []
    else:
        img_files = []
        md_table_files = []

#    img_files.sort(key=lambda x: int(re.split(r'(\d.*)', x.split('_')[-1].split('.png')[0])[1]))
    # sort numbers by value so that figure 2 comes before figure 10
    img_files.sort(key=lambda x: [int(i) if i.isdigit() else i for i in re.split(r'(\d+)', x)])

    sorted_files = []
    # get all tables and figures in folder
    for img in img_files:
        if 'table' in img:
            sorted_files.append(img)
    for img in img_files:
        if 'figure' in img and re.split(r'(\d.*)', img.split('_')[-1].split('.png')[0])[0] == '':
            sorted_files.append(img)
    for img in img_files:
        if 'figure' in img and re.split(r'(\d.*)', img.split('_')[-1].split('.png')[0])[0] == 'h':
            sorted_files.append(img)
    for img in img_files:
        if 'figure' in img and re.split(r'(\d.*)', img.split('_')[-1].split('.png')[0])[0] == 'm':
            sorted_files.append(img)

    # write to markdown files
    md_file = open(pathlib.Path.joinpath(destination_directory, 'section_' + section + '.md'), 'w', encoding='utf-8')
    section_headers = {
        'tf': '# Section 7 - Building Thermal Envelope and Fabric Load Tests\n',
        'ce_a': '# Section 9 - HVAC Equipment Performance Tests CE100 through CE200\n',
        'ce_b': '# Section 9 - HVAC Equipment Performance Tests CE300 through CE545\n',
        'he': '# Section 10 - Heating Equipment Performance Tests\n',
    }
    md_file.write(section_headers.get(section, '# Section ' + section.upper() + '\n'))

    # append each mark down file to the end
    md_table_files.sort()
    md_file.write('\n')
    for md_table_file in md_table_files:
        with open(pathlib.Path.joinpath(destination_directory, 'images', md_table_file), 'r', encoding='utf-8') as f:
            md_file.write(f.read())

    for png in sorted_files:
        idx = png.split('_')[-1].split('.png')[0]
        if 'figure' in png:
            line = '![figure ' + str(idx) + '](images/' + png + ')'
            md_file.write(line + '\n')

    md_file.close()
    return md_file.name


def main(args=None):
    if hasattr(args, 'version') and args.version:
        version = get_property('__version__')
        print('ASHRAE 140 Automation Version: {}'.format(version))
        return
    # set the arg defaults for testing when Namespace is used
    if not hasattr(args, 'logger_level'):
        args.logger_level = 'WARNING'
    if getattr(args, 'write_logs', None):
        logger_name = 'file_logger'
    else:
        logger_name = 'console_only_logger'
    if getattr(args, 'render_graphics'):
        render_from_input = True
    else:
        render_from_input = False
    processed_files = []
    failures = []
    rendered = []
    spreadsheets_expected = 0
    spreadsheets_read = 0
    for f in args.files:
        # Check files argument input.  If it's a directory then make a list of all files contained within.
        f = pathlib.Path(f).joinpath(root_directory, f)
        if pathlib.Path(f).exists():
            if pathlib.Path(f).is_dir():
                input_files = [i for i in f.rglob('*') if i.is_file() and i.suffix not in ['.py', '.pyc']]
            else:
                input_files = [f, ]
        else:
            print('Error: file not found: {}'.format(str(f)))
            failures.append('file not found: {}'.format(display_path(f)))
            continue
        for input_file in input_files:
            if 'input' in input_file.parts:
                spreadsheets_expected += 1
                try:
                    ip = InputProcessor(
                        logger_level=args.logger_level,
                        logger_name=logger_name,
                        input_file_location=str(input_file))
                    ip.logger.info('Processing file: {}'.format(ip.input_file_location))
                    output_file = ip.run()
                    spreadsheets_read += 1
                    if render_from_input:
                        processed_files.append(output_file)
                except Exception:
                    # continue with the remaining files so that all failures are reported
                    traceback.print_exc()
                    print('Error: failed to process file: {}'.format(str(input_file)))
                    failures.append('spreadsheet could not be read: {}'.format(display_path(input_file)))
        for input_file in input_files + processed_files:
            # Ignore base files used as comparisons for renderings
            if 'processed' in input_file.parts and not is_baseline(input_file):
                result = create_images(input_file=input_file, args=args, logger_name=logger_name)
                failures += result['failures']
                rendered.append(result)

        # create a markdown file to list all figures and tables in the rendered folder.  Base files are
        # not rendered so they have no folder to write to.
        if 'processed' in f.parts and not is_baseline(f):
            create_markdown(input_file=f)
    if getattr(args, 'summary_file', None):
        with open(args.summary_file, 'w') as summary_file:
            json.dump({
                'spreadsheets_expected': spreadsheets_expected,
                'spreadsheets_read': spreadsheets_read,
                'rendered': rendered,
                'failures': failures}, summary_file)
    return failures


if __name__ == "__main__":
    ip_parser = build_parser()
    ip_parser_args, unknown_args = ip_parser.parse_known_args()
    # If unknown arguments are passed, and no file specified, then put the arguments
    #  in the file namespace.
    if not ip_parser_args.files and unknown_args:
        ip_parser_args.files = unknown_args
    if not ip_parser_args.files:
        ip_parser.print_help()
        raise FileNotFoundError('No Files specified for processing')
    all_failures = main(ip_parser_args)
    logging.shutdown()
    if all_failures:
        # exit with an error so that the workflow run fails
        sys.exit('Failed to process or render:\n  ' + '\n  '.join(all_failures))
