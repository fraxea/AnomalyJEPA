"""Copy only final model and small reports from scratch to persistent storage."""
from pathlib import Path
import shutil

REPORT_FILES = ('config.json', 'protocol.json', 'encoder.json', 'training_history.csv',
                'training_summary.json', 'metrics.json', 'run_summary.json', 'github_source.json')


def export_results(run_dir, config):
    if config.get('artifact_root') is None:
        return None
    run_dir = Path(run_dir)
    destination = Path(config['artifact_root']) / run_dir.name
    if destination.resolve() == run_dir.resolve():
        raise ValueError('artifact_root must differ from scratch output_root')
    destination.mkdir(parents=True, exist_ok=True)
    for name in ('final.pt', *REPORT_FILES):
        source, target = run_dir / name, destination / name
        if not source.is_file():
            continue
        # The final checkpoint is immutable. Reports are refreshed after evaluation.
        if name == 'final.pt' and target.exists() and target.stat().st_size == source.stat().st_size:
            continue
        temporary = destination / (name + '.part')
        shutil.copyfile(source, temporary)
        temporary.replace(target)
    return destination
