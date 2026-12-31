import collections
import math
import os.path
import unittest
import tempfile
import pathlib
import sys
from argparse import Namespace
from unittest import mock

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

matplotlib.use('Agg')
this_script_path = pathlib.Path(__file__)
sys.path.append(str(this_script_path.parent.parent.joinpath('src', )))
from src.main import create_images, create_markdown, is_baseline, main
from src.excel_processor import ExcelProcessor
from src.graphics_renderer import GraphicsRenderer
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

    def test_he_example_programs_are_not_rendered(self):
        for name, baseline in (('analytical/0', True), ('doe21e/c133', True), ('energyplus/1.0.2', True),
                               ('esp-r-hot3000/1.7', True), ('trnsys/18.06.0002', False), ('test/0.0.0', False)):
            with self.subTest(name=name):
                self.assertEqual(is_baseline(pathlib.Path('processed', name, 'std140_he_output.json')), baseline)
        return

    def test_ce_a_program_name_is_found_in_either_cell(self):
        def get_information(name_cells, short_heading):
            processor = ExcelProcessor.__new__(ExcelProcessor)
            processor.logger = mock.Mock()
            processor._get_data = mock.Mock(return_value=pd.DataFrame([
                ['Program Name and Version (with full build detail):'] + [None] * 4,
                [name_cells[0], None, None, None, name_cells[1]],
                ['Program Version Release Date:', None, None, None, '2024-07-17'],
                [short_heading, None, None, None, 'Short'],
                ['Results Submission Date:', None, None, None, '2024-08-19']]))
            information = processor._extract_ce_a_identifying_information()
            processor.logger.error.assert_not_called()
            return information

        for name_cells, short_heading in (((None, 'Program 1'), 'Program Name for Tables and Charts:'),
                                          (('Program 1', None), 'Program Name for Tables and Charts (short):')):
            with self.subTest(name_cells=name_cells):
                information = get_information(name_cells, short_heading)
                self.assertEqual(information['software_name'], 'Program 1')
                self.assertEqual(information['program_name_short'], 'Short')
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

    def render_table(self, section_type, column_headings, data_table):
        """ Get the text of a table with statistics without loading any results """
        gr = GraphicsRenderer.__new__(GraphicsRenderer)
        gr._section_type = section_type
        gr.model_results_file = pathlib.Path('processed', 'program', '1', 'std140_output.json')
        row_headings = ['row {}'.format(i) for i in range(len(data_table))]
        table = gr._add_stats_to_table(row_headings, column_headings, data_table)
        with tempfile.TemporaryDirectory() as directory:
            gr._make_markdown_from_table('table', 'Caption', table, ['$$ note'], pathlib.Path(directory))
            text = pathlib.Path(directory, 'program', '1', 'images', 'std140_output-table.md').read_text()
        dev_index = table[0].index('Dev % $$')
        return [row[dev_index] for row in table[1:]], text

    def test_degree_symbol_is_written_as_utf_8(self):
        # the default encoding depends on the computer, but GitHub always shows the files as UTF-8
        gr = GraphicsRenderer.__new__(GraphicsRenderer)
        gr.model_results_file = pathlib.Path('processed', 'program', '1', 'std140_he_output.json')
        with tempfile.TemporaryDirectory() as directory:
            images = pathlib.Path(directory, 'rendered', 'images')
            gr._make_markdown_from_table('table', 'Temperature (°C)', [['Case'], ['HE210']], [], images)
            with mock.patch('src.main.root_directory', pathlib.Path(directory)):
                create_markdown(gr.model_results_file)
            for file in ('images/std140_he_output-table.md', 'section_he.md'):
                with self.subTest(file=file):
                    self.assertIn('# Temperature (°C)', images.joinpath('program', '1', file).read_bytes().decode('utf-8'))
        return

    def test_dev_percent_symbols_have_footnotes(self):
        above_note = 'In the Dev % column, >> means above 250%.'
        dash_note = 'In the Dev % column, a dash (-) means it cannot be calculated'
        headings = ['Case', 'A', 'B', 'Tested']
        number = [9.0, 11.0, 10.0]
        limit = [-0.25, 2.25, 1.0]  # exactly 250%
        above = [-1.0, 1.5, 0.0]
        zero_mean = [0.0, 0.0, 0.0]

        dev, text = self.render_table('TF', headings, [number, limit])
        self.assertEqual(dev, ['20.0', '250.0'])
        self.assertNotIn(above_note, text)
        self.assertNotIn(dash_note, text)

        dev, text = self.render_table('TF', headings, [number, above])
        self.assertEqual(dev, ['20.0', '>>'])
        self.assertIn(above_note, text)
        self.assertNotIn(dash_note, text)

        dev, text = self.render_table('TF', headings, [number, zero_mean])
        self.assertEqual(dev, ['20.0', '-'])
        self.assertNotIn(above_note, text)
        self.assertIn(dash_note, text)
        # a line that starts with a symbol would be shown as a block quote or a list
        self.assertFalse([i for i in text.splitlines() if i.startswith(('>', '-'))])
        return

    def test_dev_percent_without_analytical_mean_is_a_dash(self):
        nan = float('nan')
        headings = ['Case', 'A', 'B', 'Analytical 1', 'Analytical 2', 'Analytical 3', 'Tested']
        dev, text = self.render_table('CE_a', headings, [[1.0, 2.0, nan, nan, nan, 1.0]])
        self.assertEqual(dev, ['-'])
        self.assertIn('a dash (-) means', text)
        return

    def test_tf_blank_monthly_peak_is_zero_without_heating(self):
        months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

        def get_results(changed_months):
            """ Get results with peaks of 3 kW for case 600 and 1 kW for case 900 except for the changed months """
            case_600 = {month: {'peak_heating_kw': 3.0, 'total_heating_kwh': 50.0} for month in months}
            case_900 = {month: {'peak_heating_kw': 1.0, 'total_heating_kwh': 20.0} for month in months}
            return {'identifying_information': {'software_name': 'Program'},
                    'monthly_conditioned_zone_loads': {'600': case_600, '900': {**case_900, **changed_months}}}

        blank = float('nan')
        gr = GraphicsRenderer.__new__(GraphicsRenderer)
        gr._section_type = 'TF'
        gr.json_data = {
            'blank peaks': get_results({
                'Jun': {'peak_heating_kw': blank, 'total_heating_kwh': 0.0},
                'Jul': {'peak_heating_kw': blank, 'total_heating_kwh': 5.0},
                'Aug': {'peak_heating_kw': blank, 'total_heating_kwh': blank}}),
            'complete': get_results({}),
            'tested': get_results({})}
        gr._make_markdown_from_table = mock.Mock()
        gr._create_bar_plot = mock.Mock(return_value=(None, None))

        gr.render_section_tf_table_b8_m5c()
        table = {row[0]: row[1] for row in gr._make_markdown_from_table.call_args.args[2][1:]}
        gr.render_section_tf_figure_b8_m11()
        figure = dict(zip(months, gr._create_bar_plot.call_args.kwargs['data'][0]))
        for month, expected in (('May', 2.0), ('Jun', 3.0)):
            self.assertEqual(float(table[month]), expected)
            self.assertEqual(figure[month], expected)
        for month in ('Jul', 'Aug'):  # the peak is missing, since there is heating or it is not known
            self.assertEqual(table[month], 'nan')
            self.assertTrue(math.isnan(figure[month]))
        return

    def test_tf_sky_temperature_figures_show_the_alternative_values(self):
        def get_results(name, temperature):
            hours = {'hour': {str(hour): {'C': temperature} for hour in range(1, 25)}}
            return {'identifying_information': {'software_name': name},
                    'sky_temperature_output': {
                        '600': {key: {'C': temperature} for key in ('Average', 'Minimum', 'Maximum')}},
                    'specific_day_hourly_output': {
                        '600': {'sky_temperature': dict.fromkeys(('feb_1', 'may_4', 'july_14'), hours)}}}

        gr = GraphicsRenderer.__new__(GraphicsRenderer)
        gr.json_data = {'a': get_results('Program', -10.0), 'b': get_results('Tested', -20.0)}
        gr._create_bar_plot = mock.Mock(return_value=(None, None))
        gr.render_section_tf_figure_b8_6()
        arguments = gr._create_bar_plot.call_args.kwargs
        self.assertEqual(arguments['programs'], ['Program', 'TestSpec-Alt', 'Tested'])
        self.assertEqual(arguments['data'], [[-10.0] * 3, [-5.9, -46.85, 24.62], [-20.0] * 3])

        gr._set_theme = mock.Mock(side_effect=lambda fig, ax: (fig, ax))
        gr.colors = ['blue', 'green']
        gr.markers = ['o', '^']
        gr._make_image_from_plt = mock.Mock()
        for render_function, second_day in (
                (gr.render_section_tf_figure_b8_h10, 'may_4'), (gr.render_section_tf_figure_b8_h11, 'july_14')):
            with self.subTest(second_day=second_day):
                fig, ax = render_function()
                self.addCleanup(plt.close, fig)
                lines = ax.get_lines()
                self.assertEqual([line.get_color() for line in lines], ['blue'] * 2 + ['magenta'] * 2 + ['green'] * 2)
                self.assertEqual([line.get_linestyle() for line in lines], ['-', '-', '--', '--', '-', '-'])
                self.assertEqual(ax.get_legend_handles_labels()[1], ['Program', 'TestSpec-Alt', 'Tested'])
                for line, day in zip(lines[2:4], ('feb_1', second_day)):
                    self.assertEqual(list(line.get_xdata()), list(range(1, 25)))
                    self.assertEqual(list(line.get_ydata()), gr.test_spec_alt_hourly[day])
        return

    def test_tf_alternative_sky_temperature_table_marks_its_footnote(self):
        def get_results(name, temperature):
            time_stamp = {'C': temperature, 'Month': 'Jan', 'Day': 1, 'Hour': 5}
            return {'identifying_information': {'software_name': name},
                    'sky_temperature_output': {'600': dict.fromkeys(('Average', 'Minimum', 'Maximum'), time_stamp)}}

        gr = GraphicsRenderer.__new__(GraphicsRenderer)
        gr.json_data = {'a': get_results('Program', -10.0), 'b': get_results('Tested', -20.0)}
        gr._make_markdown_from_table = mock.Mock()
        gr.render_section_tf_table_b8_16_alt()
        _, _, table, footnotes = gr._make_markdown_from_table.call_args.args
        # the footnote starts with the mark that is used in the table
        marked_rows = [row for row in table if row[0].endswith(' ' + footnotes[0].split()[0])]
        self.assertEqual([row[0] for row in marked_rows], ['(Max-Min)/Mean $$'])
        # the mean of -10.0 and -5.9
        self.assertEqual(marked_rows[0][2], '51.6')
        return

    def get_ce_b_renderer(self, keys, programs):
        """ Get a renderer with annual results of 100 for all cases except for the changed values of each program """
        cases = [
            'CE300', 'CE310', 'CE320', 'CE330', 'CE340', 'CE350', 'CE360', 'CE400', 'CE410', 'CE420', 'CE430', 'CE440',
            'CE500', 'CE500 May-Sep', 'CE510 May-Sep', 'CE520', 'CE525', 'CE530', 'CE540', 'CE545']
        gr = GraphicsRenderer.__new__(GraphicsRenderer)
        gr._section_type = 'CE_b'
        gr.json_data = {program: {
            'identifying_information': {'software_name': program},
            'annual_sums_means': {case: dict.fromkeys(keys, changed_values.get(case, 100.0)) for case in cases}}
            for program, changed_values in programs.items()}
        gr._create_plotly_bar = mock.Mock()
        gr._make_markdown_from_table = mock.Mock()
        return gr

    def test_ce_b_delta_chart_scaling(self):
        gr = self.get_ce_b_renderer(
            keys=['cooling_energy_total_kWh', 'evaporator_load_sensible_kWh', 'evaporator_load_latent_kWh'],
            programs={'Program': {'CE350': 140.0, 'CE360': 500.0, 'CE500': 300.0, 'CE510 May-Sep': 900.0}})

        def get_bars(render_function):
            """ Get the bars that are not zero as a dictionary of label and value """
            render_function()
            _, data_table, row_headings = gr._create_plotly_bar.call_args.args[:3]
            return {label: row[0] for label, row in zip(row_headings, data_table) if row[0]}

        set_up = {'CE350-CE300, Tstat Set Up': 40.0}
        dry_coil = {'CE530-CE500, Dry Coil': -200.0}
        self.assertEqual(get_bars(gr.render_section_ce_b_chart_b16_5_2_2), {
            **set_up, **dry_coil,
            '(CE360-CE300)/4, Overload': 100.0, '(CE500-CE300)/2, 0%OA': 100.0, '(CE510-CE500)/4, PLR': 200.0})
        self.assertEqual(get_bars(gr.render_section_ce_b_chart_b16_5_2_15), {
            **set_up, **dry_coil,
            '(CE360-CE300)/4, Overload': 100.0, 'CE500-CE300, 0%OA': 200.0, '(CE510-CE500)/4, PLR': 200.0})
        self.assertIn('CE350-CE300 divided by 4', gr._create_plotly_bar.call_args.kwargs['note'])
        self.assertEqual(get_bars(gr.render_section_ce_b_chart_b16_5_2_18), {
            **set_up, **dry_coil,
            'CE360-CE300, Overload': 400.0, 'CE500-CE300, 0%OA': 200.0, 'CE510-CE500, PLR': 800.0})
        return

    def test_ce_b_specific_day_labels(self):
        gr = self.get_ce_b_renderer(keys=[], programs={'Program': {}, 'Other': {}, 'Tested': {}})
        for json_obj in gr.json_data.values():
            for case in ('ce500', 'ce530'):
                json_obj[case + '_avg_daily'] = {'April 30': {'cop2': 3.0}, 'June 25': {'cop2': 2.0}}
        gr.render_section_ce_b_table_b16_5_2_09b()
        _, _, table, _ = gr._make_markdown_from_table.call_args.args
        self.assertEqual([row[0] for row in table[1:]], [
            'CE500 April 30', 'CE500 June 25', 'Delta CE500', 'CE530 April 30', 'CE530 June 25', 'Delta CE530'])
        _, data_table, labels = gr._create_plotly_bar.call_args.args[:3]
        self.assertEqual(labels, [
            'CE500 April 30', 'CE500 June 25', 'CE500 ODB Sensitivity',
            'CE530 April 30', 'CE530 June 25', 'CE530 ODB Sensitivity'])
        self.assertEqual([row[0] for row in data_table], [3.0, 2.0, -1.0] * 2)
        return

    def test_ce_b_humidity_differences_have_a_note(self):
        # the DOE programs have May-Sep results but no annual result for CE500
        gr = self.get_ce_b_renderer(
            keys=['zone_humidity_ratio_kg_kg', 'zone_relative_humidity_perc', 'cop2'],
            programs={'DOE': {'CE500': float('nan'), 'CE510 May-Sep': 99.0}, 'EnergyPlus': {}, 'Tested': {}})
        for render_function in (gr.render_section_ce_b_table_b16_5_2_21a, gr.render_section_ce_b_table_b16_5_2_21b):
            render_function()
            _, _, table, footnotes = gr._make_markdown_from_table.call_args.args
            doe_values = {row[0]: row[1] for row in table[1:]}
            self.assertEqual(float(doe_values['CE510-CE500']), -1.0)
            self.assertEqual(doe_values['CE530-CE500'], 'nan')
            self.assertIn(gr.doe_humidity_note, footnotes)
        gr.render_section_ce_b_table_b16_5_2_20a()
        self.assertNotIn(gr.doe_humidity_note, gr._make_markdown_from_table.call_args.args[3])
        gr.render_section_ce_b_chart_b16_5_2_38()
        self.assertEqual(gr._create_plotly_bar.call_args.kwargs['note'], gr.doe_humidity_note)
        return

    def test_ce_b_hourly_compressor_leaves_out_the_condenser_fan(self):
        # EnergyPlus and the tested program have no condenser fan result, but only EnergyPlus is known to include it
        gr = self.get_ce_b_renderer(keys=[], programs={'DOE': {}, 'EnergyPlus': {}, 'Tested': {}})
        gr.model_name = 'Tested'
        results = {'DOE': (100.0, 10.0), 'EnergyPlus': (150.0, math.nan), 'Tested': (120.0, math.nan)}
        for program, (compressor, fan) in results.items():
            hour_results = collections.defaultdict(lambda: 1.0, compressor_Wh=compressor, condenser_fans_Wh=fan)
            gr.json_data[program]['june28_hourly'] = {str(hour): hour_results for hour in range(1, 25)}

        gr.render_section_ce_b_table_b16_5_2_29a()
        _, _, table, footnotes = gr._make_markdown_from_table.call_args.args
        self.assertEqual(len(table), 25)
        for row in table[1:]:
            self.assertEqual([row[1], row[2], row[-1]], ['100', 'nan', '120'])
            self.assertEqual(row[table[0].index('Mean')], '100')
        self.assertEqual(footnotes, [gr.compressor_left_out_note])
        gr.render_section_ce_b_table_b16_5_2_29c()
        self.assertEqual(gr._make_markdown_from_table.call_args.args[3], [])

        # the tables of the separate programs show the results as submitted
        gr._make_markdown_from_table.reset_mock()
        gr.render_section_ce_b_table_b16_5_2_16()
        tables = [call.args for call in gr._make_markdown_from_table.call_args_list]
        self.assertEqual([table[1][1] for _, _, table, _ in tables], ['100', '150', '120'])
        self.assertEqual([footnotes for _, _, _, footnotes in tables], [[], [gr.compressor_with_fan_note], []])
        return

    def test_ce_a_sensitivity_tables_use_the_analytical_mean(self):
        cases = [
            'CE100', 'CE110', 'CE120', 'CE130', 'CE140', 'CE150', 'CE160', 'CE165', 'CE170', 'CE180', 'CE185', 'CE190',
            'CE195', 'CE200']
        # two example programs, three analytical solutions, and the tested program
        ce180_values = {'A': 1190.0, 'B': 1210.0, 'TUD': 1100.0, 'HTAL1': 1100.0, 'HTAL2': 1100.0, 'Tested': 1200.0}
        gr = GraphicsRenderer.__new__(GraphicsRenderer)
        gr._section_type = 'CE_a'
        gr.json_data = {program: {
            'identifying_information': {'software_column_name': program},
            'main_table': {case: collections.defaultdict(lambda value=(ce180 if case == 'CE180' else 100.0): value)
                           for case in cases}}
            for program, ce180 in ce180_values.items()}
        gr._create_plotly_bar = mock.Mock()
        gr._make_markdown_from_table = mock.Mock()
        for table in ('07a', '07b', '07c', '07d', '08a', '08b', '08c', '08d'):
            with self.subTest(table=table):
                getattr(gr, f'render_section_ce_a_table_b16_5_1_{table}')()
                _, _, text_table, footnotes = gr._make_markdown_from_table.call_args.args
                dev_column = next(i for i, heading in enumerate(text_table[0]) if 'Dev %' in heading)
                dev = {row[0]: row[dev_column] for row in text_table[1:]}
                # 20 / 1000 is 2.0% with the analytical mean, but would be 1.8% with the mean of the example programs
                self.assertEqual(dev['CE180-CE150'], '2.0')
                self.assertEqual(dev['CE190-CE180'], '2.0')  # the mean is negative
                self.assertIn('Mean of Analytical Solutions', footnotes[0])
                self.assertEqual(any('CE190-CE180' in footnote for footnote in footnotes), table == '08d')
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
