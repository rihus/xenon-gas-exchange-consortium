"""Make reports."""

import os
import sys
from typing import Any, Dict
import numbers

import numpy as np
from weasyprint import CSS, HTML
from pathlib import Path
import PyPDF2
from git.repo import Repo

sys.path.append("..")
from utils import constants


def get_git_branch() -> str:
    """Get the current git branch.

    Returns:
        str: current git branch and short commit hash,
             if not in git repo, return "unknown"
    """
    try:
        repo = Repo("./")
        commit_hash_short = repo.head.commit.hexsha[:7]
        branch = repo.active_branch.name
        return f"{branch}@{commit_hash_short}"
    except Exception:
        return "unknown"


# RH: every report page is one sheet (@page 850 x 460 pt in report_reset.css). A long subject id
# (e.g. Breathe-Xe-001_ses-20261117) wrapped the page title onto a second line; the page body then
# no longer fit, so WeasyPrint put it on a second sheet: a blank page before each page and the
# bottom table cut off. Render, and while the page runs over one sheet, step the title font down.
TITLE_FONT_PT = (20, 18, 16, 14, 12, 10)


def write_one_page_pdf(html_content: str, project_root: Path, path: str):
    """Write a one-sheet report page to PDF, shrinking the title until it fits one sheet.

    Args:
        html_content (str): rendered HTML of the page
        project_root (Path): base for the relative asset / tmp URLs
        path (str): path to save the PDF to
    """
    html = HTML(string=html_content, base_url=str(project_root))
    for size in TITLE_FONT_PT:
        # user stylesheet: needs !important to beat the page's own CSS
        title_css = CSS(
            string=f"#big-title, .title-container p {{ font-size: {size}pt !important; }}"
        )
        document = html.render(stylesheets=[title_css], dpi=300)
        if len(document.pages) == 1:
            break
    else:
        print(
            f"WARNING: report page {os.path.basename(path)} runs onto "
            f"{len(document.pages)} pages even with a {size} pt title"
        )
    document.write_pdf(target=path, dpi=300)


def format_dict(dict_stats: Dict[str, Any]) -> Dict[str, Any]:
    """Format dictionary for report.

    Rounds values to specified decimal places. If unspecified, rounds to 2 places.
    Args:
        dict_stats (Dict[str, Any]): dictionary of statistics
    Returns:
        Dict[str, Any]: formatted dictionary
    """
    # list of variables to round to 0 decimal places
    list_round_0 = [
        constants.StatsIOFields.VENT_DEFECT_PCT,
        constants.StatsIOFields.VENT_LOW_PCT,
        constants.StatsIOFields.VENT_HIGH_PCT,
        constants.StatsIOFields.RBC_DEFECT_PCT,
        constants.StatsIOFields.RBC_LOW_PCT,
        constants.StatsIOFields.RBC_HIGH_PCT,
        constants.StatsIOFields.MEMBRANE_DEFECT_PCT,
        constants.StatsIOFields.MEMBRANE_LOW_PCT,
        constants.StatsIOFields.MEMBRANE_HIGH_PCT,
    ]
    # list of variables to round to 1 decimal places
    list_round_1 = [
        constants.StatsIOFields.MEMBRANE_SNR,
        constants.StatsIOFields.RBC_SNR,
        constants.StatsIOFields.VENT_SNR,
        constants.StatsIOFields.OSC_DEFECT_PCT,
        constants.StatsIOFields.OSC_LOW_PCT,
        constants.StatsIOFields.OSC_DEFECTLOW_PCT,
        constants.StatsIOFields.OSC_HIGH_PCT,
        constants.StatsIOFields.OSC_MEAN,
        constants.StatsIOFields.OSC_NEGATIVE_PCT,
        constants.StatsIOFields.RBC_HIGH_SNR,
        constants.StatsIOFields.RBC_LOW_SNR,
        constants.StatsIOFields.DISSOLVED_SNR,
        constants.StatsIOFields.OSC_DEFECT_PCT_CORR,
        constants.StatsIOFields.OSC_LOW_PCT_CORR,
        constants.StatsIOFields.OSC_DEFECTLOW_PCT_CORR,
        constants.StatsIOFields.OSC_HIGH_PCT_CORR,
        constants.StatsIOFields.OSC_MEAN_CORR,
        constants.StatsIOFields.OSC_NEGATIVE_PCT_CORR,
    ]
    # list of variables to round to 3 decimal places
    list_round_3 = [
        constants.StatsIOFields.RBC_M_RATIO,
        # RH: RBC:membrane ratio from imaging
        constants.StatsIOFields.RBC2MEMBRANE_MEAN,
        constants.StatsIOFields.RBC2MEMBRANE_MEDIAN,
        constants.StatsIOFields.RBC2MEMBRANE_STDDEV,
    ]
    # list of variables to output to multiply by 100 for readabiltiy
    list_mult_100 = [
        constants.StatsIOFields.RBC_MEAN,
        constants.StatsIOFields.MEMBRANE_MEAN,
        constants.StatsIOFields.RBC_MEDIAN,
        constants.StatsIOFields.MEMBRANE_MEDIAN,
        constants.StatsIOFields.RBC_STDDEV,
        constants.StatsIOFields.MEMBRANE_STDDEV,
    ]

    for key in dict_stats.keys():
        if isinstance(dict_stats[key], float) and key in list_round_0:
            dict_stats[key] = int(np.round(dict_stats[key], 0))
        elif isinstance(dict_stats[key], float) and key in list_round_1:
            dict_stats[key] = np.round(dict_stats[key], 1)
        elif isinstance(dict_stats[key], float) and key in list_round_3:
            dict_stats[key] = np.round(dict_stats[key], 3)
        elif isinstance(dict_stats[key], float) and key in list_mult_100:
            dict_stats[key] = np.round(dict_stats[key] * 100, 2)
        elif isinstance(dict_stats[key], float) and (
            key not in list_round_3
            or key not in list_round_0
            or key not in list_mult_100
        ):
            dict_stats[key] = np.round(dict_stats[key], 2)

    return dict_stats


def clinical(dict_stats: Dict[str, Any], path: str):
    """Make clinical report with colormap images.

    First converts dictionary to html format. Then saves to path.
    Args:
        dict_stats (Dict[str, Any]): dictionary of statistics
        path (str): path to save report
    """
    dict_stats = format_dict(dict_stats)
    current_path = os.path.dirname(__file__)
    path_clinical = os.path.abspath(
        os.path.join(current_path, os.pardir, "assets", "html", "clinical.html")
    )
    path_html = os.path.join("tmp", "clinical.html")
    # write report to html
    with open(path_clinical, "r") as f:
        file = f.read()
        rendered = file.format(**dict_stats)
        rendered = rendered.replace("../assets/", "assets/").replace("../tmp/", "tmp/")
    with open(path_html, "w") as o:
        o.write(rendered)
    # write html report to pdf
    # Define project root explicitly
    project_root = Path(__file__).resolve().parents[1]
    # Read the rendered HTML as text
    with open(path_html, "r", encoding="utf-8") as f:
        html_content = f.read()
    # Render PDF from HTML string, ensuring correct base for relative URLs
    write_one_page_pdf(html_content, project_root, path)


def grayscale(dict_stats: Dict[str, Any], path: str):
    """Make clinical report with grayscale images.

    First converts dictionary to html format. Then saves to path.
    Args:
        dict_stats (Dict[str, Any]): dictionary of statistics
        path (str): path to save report
    """
    dict_stats = format_dict(dict_stats)
    current_path = os.path.dirname(__file__)
    path_clinical = os.path.abspath(
        os.path.join(current_path, os.pardir, "assets", "html", "grayscale.html")
    )
    path_html = os.path.join("tmp", "grayscale.html")
    # write report to html
    with open(path_clinical, "r") as f:
        file = f.read()
        rendered = file.format(**dict_stats)
        rendered = rendered.replace("../assets/", "assets/").replace("../tmp/", "tmp/")
    with open(path_html, "w") as o:
        o.write(rendered)
    # write html report to pdf
    # Define project root explicitly
    project_root = Path(__file__).resolve().parents[1]
    # Read the rendered HTML as text
    with open(path_html, "r", encoding="utf-8") as f:
        html_content = f.read()
    # Render PDF from HTML string, ensuring correct base for relative URLs
    write_one_page_pdf(html_content, project_root, path)


def grayscale_cor(dict_stats: Dict[str, Any], path: str):
    """Make clinical report with corrected grayscale images.

    First converts dictionary to html format. Then saves to path.
    Args:
        dict_stats (Dict[str, Any]): dictionary of statistics
        path (str): path to save report
    """
    dict_stats = format_dict(dict_stats)
    current_path = os.path.dirname(__file__)
    path_clinical = os.path.abspath(
        os.path.join(current_path, os.pardir, "assets", "html", "grayscale_cor.html")
    )
    path_html = os.path.join("tmp", "grayscale_cor.html")
    # write report to html
    with open(path_clinical, "r") as f:
        file = f.read()
        rendered = file.format(**dict_stats)
        rendered = rendered.replace("../assets/", "assets/").replace("../tmp/", "tmp/")
    with open(path_html, "w") as o:
        o.write(rendered)
    # write html report to pdf
    # Define project root explicitly
    project_root = Path(__file__).resolve().parents[1]
    # Read the rendered HTML as text
    with open(path_html, "r", encoding="utf-8") as f:
        html_content = f.read()
    # Render PDF from HTML string, ensuring correct base for relative URLs
    write_one_page_pdf(html_content, project_root, path)


def intro(dict_info: Dict[str, Any], path: str):
    """Make info report.

    First converts dictionary to html format. Then saves to path.
    Args:
        dict_info (Dict[str, Any]): dictionary of statistics
        path (str): path to save report
    """
    dict_info = format_dict(dict_info)
    current_path = os.path.dirname(__file__)
    path_clinical = os.path.abspath(
        os.path.join(current_path, os.pardir, "assets", "html", "intro.html")
    )
    path_html = os.path.join("tmp", "intro.html")
    # write report to html
    with open(path_clinical, "r") as f:
        file = f.read()
        rendered = file.format(**dict_info)
        rendered = rendered.replace("../assets/", "assets/").replace("../tmp/", "tmp/")
    with open(path_html, "w") as o:
        o.write(rendered)
    # write html to pdf
    # Define project root explicitly
    project_root = Path(__file__).resolve().parents[1]
    # Read the rendered HTML as text
    with open(path_html, "r", encoding="utf-8") as f:
        html_content = f.read()
    # Render PDF from HTML string, ensuring correct base for relative URLs
    write_one_page_pdf(html_content, project_root, path)


def qa(dict_stats: Dict[str, Any], path: str):
    """Make quality assurance report.

    First converts dictionary to html format. Then saves to path.
    Args:
        dict_info (Dict[str, Any]): dictionary of statistics
        path (str): path to save report
    """
    dict_stats = format_dict(dict_stats)
    current_path = os.path.dirname(__file__)
    path_clinical = os.path.abspath(
        os.path.join(current_path, os.pardir, "assets", "html", "qa.html")
    )
    path_html = os.path.join("tmp", "qa.html")
    # write report to html
    with open(path_clinical, "r") as f:
        file = f.read()
        rendered = file.format(**dict_stats)
        rendered = rendered.replace("../assets/", "assets/").replace("../tmp/", "tmp/")
    with open(path_html, "w") as o:
        o.write(rendered)
    # write html report to pdf
    # Define project root explicitly
    project_root = Path(__file__).resolve().parents[1]
    # Read the rendered HTML as text
    with open(path_html, "r", encoding="utf-8") as f:
        html_content = f.read()
    # Render PDF from HTML string, ensuring correct base for relative URLs
    write_one_page_pdf(html_content, project_root, path)


def clinical_osc_imaging(dict_stats: dict[str, Any], path: str):
    """Make clinical report.

    First converts dictionary to html format. Then saves to path.
    Args:
        stats_dict (Dict[str, Any]): dictionary of statistics
        path (str): path to save report
    """
    stats_dict = format_dict(dict_stats)
    current_path = os.path.dirname(__file__)
    path_clinical = os.path.abspath(
        os.path.join(
            current_path, os.pardir, "assets", "html", "clinical_osc_imaging.html"
        )
    )
    path_html = os.path.join("tmp", "clinical_osc_imaging.html")
    # write report to html
    with open(path_clinical, "r") as f:
        file = f.read()
        rendered = file.format(**stats_dict)
        rendered = rendered.replace("../assets/", "assets/").replace("../tmp/", "tmp/")
    with open(path_html, "w") as o:
        o.write(rendered)
    # write clinical report to pdf
    # Define project root explicitly
    project_root = Path(__file__).resolve().parents[1]
    # Read the rendered HTML as text
    with open(path_html, "r", encoding="utf-8") as f:
        html_content = f.read()
    # Render PDF from HTML string, ensuring correct base for relative URLs
    write_one_page_pdf(html_content, project_root, path)


def clinical_osc_imaging_correction(dict_stats: dict[str, Any], path: str):
    """Make clinical report.

    First converts dictionary to html format. Then saves to path.
    Args:
        stats_dict (Dict[str, Any]): dictionary of statistics
        path (str): path to save report
    """
    stats_dict = format_dict(dict_stats)
    current_path = os.path.dirname(__file__)
    path_clinical = os.path.abspath(
        os.path.join(
            current_path, os.pardir, "assets", "html", "clinical_osc_imaging_corr.html"
        )
    )
    path_html = os.path.join("tmp", "clinical_osc_imaging_corr.html")
    # write report to html
    with open(path_clinical, "r") as f:
        file = f.read()
        rendered = file.format(**stats_dict)
        rendered = rendered.replace("../assets/", "assets/").replace("../tmp/", "tmp/")
    with open(path_html, "w") as o:
        o.write(rendered)
    # write clinical report to pdf
    # Define project root explicitly
    project_root = Path(__file__).resolve().parents[1]
    # Read the rendered HTML as text
    with open(path_html, "r", encoding="utf-8") as f:
        html_content = f.read()
    # Render PDF from HTML string, ensuring correct base for relative URLs
    write_one_page_pdf(html_content, project_root, path)


def combine_pdfs(pdf_list: list, path: str):
    """Combine PDFs into one.

    Args:
        pdf_list (list): list of file paths for PDFs to combine
        path (str): output path to save combined PDF to
    """

    # initialize PdfWriter object
    pdf_writer = PyPDF2.PdfWriter()

    # loop over each PDF and add it to combined PDF
    for pdf in pdf_list:
        pdf_reader = PyPDF2.PdfReader(pdf)
        for page_num in range(len(pdf_reader.pages)):
            page = pdf_reader.pages[page_num]
            pdf_writer.add_page(page)

    # save combined PDF
    with open(path, "wb") as output_file:
        pdf_writer.write(output_file)
