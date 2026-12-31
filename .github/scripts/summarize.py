"""
Write a markdown summary of what the file_processing workflow was expected to generate and what it generated.

Usage: python3 .github/scripts/summarize.py > summary.md

PROCESS_SUMMARY and RENDER_SUMMARY are the contents of the files written by the --summary_file option of src/main.py.
They are empty when the job had nothing to do or stopped early. The other environment variables are set by the workflow.
"""
import json
import os

MAX_FAILURES = 30


def total(rendered, key):
    return sum(r[key] for r in rendered)


def summarize(env):
    process = json.loads(env.get('PROCESS_SUMMARY') or '{}')
    render = json.loads(env.get('RENDER_SUMMARY') or '{}')
    failures = process.get('failures', []) + render.get('failures', [])
    rendered = render.get('rendered', [])
    stopped = [job for job in ('process', 'render') if env.get(job.upper() + '_RESULT') == 'failure']
    failed = bool(failures or stopped)
    expected, generated = total(rendered, 'expected'), total(rendered, 'generated')

    if rendered:
        title = 'Tables and charts: {} of {} expected outputs generated'.format(generated, expected)
    elif failed:
        title = 'Tables and charts: none generated'
    else:
        title = 'Tables and charts: nothing to generate, the processed files did not change'
    lines = ['### {} {}'.format(':x:' if failed else ':white_check_mark:', title), '']
    if process.get('spreadsheets_expected'):
        lines += ['Spreadsheets read: {} of {}'.format(
            process['spreadsheets_read'], process['spreadsheets_expected']), '']
    if rendered:
        lines += [
            '| Processed file | Expected | Generated | Missing | Table files | Chart files |',
            '|:---|---:|---:|---:|---:|---:|']
        for r in rendered:
            lines.append('| {} | {} | {} | {} | {} | {} |'.format(
                r['file'], r['expected'], r['generated'], r['expected'] - r['generated'], r['tables'], r['charts']))
        lines.append('| **Total** | **{}** | **{}** | **{}** | **{}** | **{}** |'.format(
            expected, generated, expected - generated, total(rendered, 'tables'), total(rendered, 'charts')))
        lines.append('')
    if failures:
        lines += ['**Failures**', '']
        lines += ['- `{}`'.format(f) for f in failures[:MAX_FAILURES]]
        if len(failures) > MAX_FAILURES:
            lines.append('- and {} more'.format(len(failures) - MAX_FAILURES))
        lines.append('')
    elif stopped:
        lines += ['The {} job stopped before it finished. See the log for the reason.'.format(stopped[0]), '']

    changed = env.get('CHANGED_COUNT')
    if failed:
        lines.append('No rendered files were committed.')
    elif changed == '0':
        lines.append('All files are identical to the ones already on the branch, so nothing was committed.')
    elif changed:
        lines.append('{} rendered files differ from the previous ones and were committed.'.format(changed))
    lines += ['', '<sub>For commit {}. Each expected output is one table or chart function, which can write a table '
              'file, a chart file, or both. [Log]({})</sub>'.format(
                  env.get('GITHUB_SHA', '')[:7], env.get('RUN_URL', ''))]
    return '\n'.join(lines)


if __name__ == '__main__':
    print(summarize(os.environ))
