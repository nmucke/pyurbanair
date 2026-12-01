"""Appendix figures and table of the autoencoder (reads only results/).

    pixi run -e dev python papers/SCALES_experiments/plot_ae_appendix.py \
        [figures_dir=...] [tables_dir=...]

Writes into `figures_dir` (PDF + PNG preview):

  ae_error_height.pdf       RMSE / sigma(z) per variable vs height
                            (plot_ae.plot_error_height, results/ae)
  ae_error_wall.pdf         RMSE and RMSE / sigma vs wall distance, one row
                            (plot_ae.plot_error_wall, results/ae)
  ae_spectra.pdf            spectra along x and y and their ratio to uDALES
                            (plot_ae.plot_spectra, results/ae)
  ae_fields_components.pdf  u, v, w of `autoencoder_fields.plot.main_cases`
                            at `main_height_m` (plot_ae_fields.plot_components,
                            results/ae_fields)

and into `tables_dir` ae_modes_accuracy.tex: size B in local, blended and
global mode with the metrics of the main-text table
(plot_ae_ablation.modes_accuracy_table, results/ae_ablation).
"""

from __future__ import annotations

import json
import logging
import pathlib

import hydra
import plot_ae
import plot_ae_ablation
import plot_ae_fields
import style
from omegaconf import DictConfig


def run(cfg: DictConfig) -> None:
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    style.apply_style()
    results = pathlib.Path(cfg.results_dir)
    figures = pathlib.Path(cfg.figures_dir)
    tables = pathlib.Path(cfg.tables_dir)
    tables.mkdir(parents=True, exist_ok=True)

    ev = cfg.autoencoder
    models = [pathlib.Path(m).name for m in ev.models]
    datasets = list(ev.datasets)
    res = plot_ae.read_results(results / "ae", models, datasets)
    models = [m for m in models if any((m, d) in res for d in datasets)]
    datasets = [d for d in datasets if any((m, d) in res for m in models)]
    plot_ae.plot_error_height(
        res, models, datasets, cfg, figures / "ae_error_height.pdf"
    )
    plot_ae.plot_error_wall(res, models, datasets, cfg, figures / "ae_error_wall.pdf")
    plot_ae.plot_spectra(res, models, datasets, cfg, figures / "ae_spectra.pdf")

    pc = cfg.autoencoder_fields.plot
    root = results / "ae_fields"
    seen = plot_ae_fields.seen_in_training(
        cfg.autoencoder_fields.setups.realistic.data_dir
    )
    cases = [plot_ae_fields.Case(root, s, t) for s, t in pc.main_cases]
    info = plot_ae_fields.plot_components(
        cases,
        [c.dataset_label(seen) for c in cases],
        float(pc.main_height_m),
        float(pc.error_m_s),
        figures / "ae_fields_components.pdf",
    )
    print(json.dumps(info, indent=1))

    out = results / "ae_ablation"
    s = plot_ae_ablation.read(out)
    (tables / "ae_modes_accuracy.tex").write_text(
        plot_ae_ablation.modes_accuracy_table(s, out)
    )
    print(
        f"Saved the autoencoder appendix figures in {figures} and the table in {tables}"
    )


@hydra.main(  # type: ignore[misc, unused-ignore]
    version_base=None, config_path="configs", config_name="scales"
)
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
