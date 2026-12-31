import os.path
import unittest
import tempfile
import pathlib
import sys
from argparse import Namespace

this_script_path = pathlib.Path(__file__)
sys.path.append(str(this_script_path.parent.parent.joinpath('src', )))
from src.main import main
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
