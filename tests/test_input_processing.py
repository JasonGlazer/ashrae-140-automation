import os.path
import unittest
import tempfile
import pathlib
import sys
from argparse import Namespace
from unittest import mock

this_script_path = pathlib.Path(__file__)
sys.path.append(str(this_script_path.parent.parent.joinpath('src', )))
from src.main import create_images, main
from src.input_processor import InputProcessor
from src.descriptors import ASHRAE140FileNotFoundError
from src.input_processor import ASHRAE140TypeError


class TestInputProcessor(unittest.TestCase):
    """
    Test the input file verification and processing into a cleansed file for vizualizations
    """

    def setup(self):
        return

    def teardown(self):
        return

    def test_version(self):
        main(
            Namespace(
                version=True))
        return

    def test_baseline_file_is_not_rendered(self):
        baseline = 'energyplus/9.0.1'
        rendered = pathlib.Path(__file__).resolve().parent.parent.joinpath('rendered', 'images', baseline)
        self.assertFalse(rendered.exists())
        # raised FileNotFoundError when a markdown file was written for a baseline program
        main(
            Namespace(
                render_graphics=None,
                files=['processed/' + baseline + '/std140_tf_output.json']))
        self.assertFalse(rendered.exists())
        return

    def test_failed_figure_is_reported_and_others_still_render(self):
        image = mock.Mock(suffix='.png')

        class BrokenRenderer:
            section_type = 'HE'
            logger = mock.Mock()

            def __init__(self, *args, **kwargs):
                return

            def render_section_he_figure_1(self):
                raise KeyError('missing')

            def render_section_he_figure_2(self):
                return

            def render_section_he_figure_3(self):
                return

        # figure 1 fails, figure 2 writes a file, and figure 3 does not write anything
        files = [{image: 1}, {image: 1}, {image: 2}, {image: 2}, {image: 2}]
        with mock.patch('src.main.GraphicsRenderer', BrokenRenderer), \
                mock.patch('src.main.get_rendered_files', side_effect=files):
            result = create_images(
                input_file=pathlib.Path('std140_he_output.json'),
                args=Namespace(logger_level='ERROR', render_graphics=None),
                logger_name='console_only_logger')
        self.assertEqual(result, {
            'file': 'std140_he_output.json', 'expected': 3, 'generated': 1, 'tables': 0, 'charts': 1,
            'failures': [
                'render_section_he_figure_1 for std140_he_output.json',
                'render_section_he_figure_3 for std140_he_output.json']})
        return

    def test_unreadable_spreadsheets_are_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            input_directory = pathlib.Path(directory).resolve().joinpath('input', 'program', '1')
            input_directory.mkdir(parents=True)
            corrupt = input_directory.joinpath('Std140_HE_Output.xlsx')
            corrupt.write_text('not a workbook')
            wrong_type = input_directory.joinpath('Std140_HE_Output.csv')
            wrong_type.write_text('not a workbook')
            missing = input_directory.joinpath('Std140_TF_Output.xlsx')
            failures = main(Namespace(render_graphics=None, files=[str(corrupt), str(wrong_type), str(missing)]))
        self.assertEqual(failures, [
            'spreadsheet could not be read: {}'.format(corrupt),
            'spreadsheet could not be read: {}'.format(wrong_type),
            'file not found: {}'.format(missing)])
        return

    def test_no_specified_file_returns_error(self):
        with self.assertRaises(AttributeError):
            main(Namespace())
        return

    # def test_valid_file_location_is_validated(self):
    #     cwd_path = os.getcwd()
    #     root_path, _ = os.path.split(cwd_path)
    #     file_location = os.path.normpath(os.path.join(root_path, 'input/EnergyPlus/9.0.1/Std140_TF_Output.xlsx'))
    #     ip = InputProcessor(input_file_location=file_location)
    #     print('ip.input_file_location', str(ip.input_file_location))
    #     print('file_location         ', str(file_location))
    #     self.assertEqual(
    #         str(ip.input_file_location), str(file_location))
    #     self.assertEqual(
    #         ip.processing_pipeline,
    #         'excel')
    #     return

    def test_valid_file_location_is_validated(self):
        ip = InputProcessor(input_file_location='input/EnergyPlus/9.0.1/Std140_TF_output.xlsx')
        print(ip.input_file_location)
        self.assertRegex(
            str(ip.input_file_location),
            r'.*(/|\\)input(/|\\)EnergyPlus(/|\\)9\.0\.1(/|\\)Std140_TF_output.xlsx$')
        self.assertEqual(
            ip.processing_pipeline,
            'excel')
        return



    def test_bad_file_path_returns_error(self):
        with self.assertRaises(ASHRAE140FileNotFoundError):
            InputProcessor(input_file_location='bad/file/path')
        return

    def test_bad_extension_returns_error(self):
        with self.assertRaises(ASHRAE140TypeError):
            with tempfile.NamedTemporaryFile(suffix='.xlssxm') as tf:
                InputProcessor(input_file_location=tf.name)
        return
