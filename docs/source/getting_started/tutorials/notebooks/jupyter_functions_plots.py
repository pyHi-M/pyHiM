#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Mar 17 14:55:21 2022

@author: Olivier Messina
"""

import glob
import io
import json
import os
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from astropy.table import Table
from IPython.display import Image, display
from matplotlib import rcParams


def copy_localization_table(input_folder):
    """Prepare an optional full-field ECSV table for clustering."""
    root = Path(input_folder)
    candidates = [
        root / f"localizations_3D_barcode_example.{suffix}"
        for suffix in ("ecsv", "dat")
    ]
    source = next((path for path in candidates if path.is_file()), None)
    if source is None:
        raise FileNotFoundError(
            f"Expected {candidates[0].name} or {candidates[1].name} in {root}"
        )
    try:
        table = Table.read(source, format="ascii.ecsv")
    except ValueError as exc:
        raise ValueError(f"{source} must contain Astropy ECSV data") from exc

    parameters = json.loads((root / "parameters.json").read_text())
    common = parameters["common"]
    segmentation = common["segmentedObjects"]
    common["buildsPWDmatrix"]["tracing_method"] = ["clustering"]
    analysis = root / "analysis_localizations"
    folder = analysis / segmentation.get("localize_3d_folder", "localize_3d") / "data"
    prefix = segmentation.get("outputFile", "localizations")
    folder.mkdir(parents=True, exist_ok=True)
    table.write(
        folder / f"{prefix}_3D_barcode.ecsv", format="ascii.ecsv", overwrite=True
    )
    (analysis / "parameters.json").write_text(json.dumps(parameters, indent=2))
    return analysis


def plot_output(input_folder, folder, pattern, title):
    """Display the first matching output without changing the working directory."""
    matches = sorted((Path(input_folder) / folder).glob(pattern))
    if not matches:
        print(
            f"No plot matching {folder}/{pattern}. Check the preceding command output."
        )
        return
    fig, axis = plt.subplots(figsize=(10, 6))
    axis.imshow(mpimg.imread(matches[0]))
    axis.set_title(title)
    axis.axis("off")
    with io.BytesIO() as buffer:
        fig.savefig(buffer, format="png", bbox_inches="tight")
        display(Image(data=buffer.getvalue()))
    plt.close(fig)


def plot_zprojection(input_folder, rt_references, titles, datatype):
    # Figure size in inches optional
    rcParams["figure.figsize"] = 15, 15

    # Enter in the folder containing the zProjected output images
    os.chdir(os.path.join(input_folder, "project"))

    if datatype == "DAPI":
        # Create list of images
        img_a = glob.glob("*DAPI*" + "*ch01*" + ".png")
        img_b = glob.glob("*DAPI*" + "*ch00*" + ".png")
        concat_images = [img_a, img_b]

    if datatype == "RT":
        # Create list of images
        img_a = glob.glob("*" + rt_references + "*" + "*ch00*" + ".png")
        img_b = glob.glob("*" + rt_references + "*" + "*ch01*" + ".png")
        concat_images = [img_a, img_b]

    # plots images
    _, ax = plt.subplots(1, 2)
    for x, file in enumerate(concat_images):
        # Read images
        Image = mpimg.imread(os.path.join(input_folder, "project", file[0]))[
            0:1000, 0:1000
        ]
        # Display images
        ax[x].set_title(titles[x])
        ax[x].imshow(Image)


def plot_alignment(input_folder, rt_references, titles):
    # Figure size in inches optional
    rcParams["figure.figsize"] = 15, 10

    reg_folder = os.path.join(input_folder, "register_global")
    # Create list of images
    png_file_list_rt_align_diff = glob.glob(
        reg_folder + os.sep + "*" + rt_references + "*" + "_referenceDifference.png"
    )
    png_list_rt_align_overlay = glob.glob(
        reg_folder + os.sep + "*" + rt_references + "*" + "_overlay" + "*" + ".png"
    )

    img_a = mpimg.imread(png_file_list_rt_align_diff[0])[
        1000:2000, 1000:2000
    ]  # Zoom in the region of interest
    img_b = mpimg.imread(png_file_list_rt_align_diff[0])[
        1000:2000, 3500:4500
    ]  # Zoom in the region of interest
    img_c = (
        mpimg.imread(png_list_rt_align_overlay[0])[1000:2000, 700:1700] * 5
    )  # Zoom in the region of interest

    # Concatenates images
    concat_images = [img_a, img_b, img_c]

    # Plot
    _, ax = plt.subplots(1, 3)
    for x, file in enumerate(titles):
        # Read images
        image = concat_images[x]
        # Display images
        ax[x].set_title(file)
        ax[x].imshow(image)


def show_plot(titles, imgs):
    if len(imgs) > 1:
        _, ax = plt.subplots(1, 2)
        for title, img, axis in zip(titles, imgs, ax):
            axis.set_title(title)
            axis.imshow(img)
    else:
        plt.imshow(imgs[0])
        plt.axis("off")


def show_plot_traces(titles, imgs, scales):
    _, ax = plt.subplots(1, 2)
    for title, img, axis, sca in zip(titles, imgs, ax, scales):
        axis.set_title(title + " (μm)")
        axis.imshow(img, extent=(0, sca, 0, sca))


def plot_segment_object(input_folder, titles, datatype, rt_references=""):
    # Figure size in inches optional
    rcParams["figure.figsize"] = 15, 10

    if datatype == "DAPI" or datatype == "RT":
        if datatype == "RT":
            loc_folder = os.path.join(input_folder, "localize_3d")
            # Create list of images
            files = glob.glob(
                loc_folder
                + os.sep
                + "*"
                + rt_references
                + "*"
                + "_3DimageNlocalizations.png"
            )
            imgs = [mpimg.imread(files[0])[500:4500, 500:4500]]

        if datatype == "DAPI":
            mask_folder = os.path.join(input_folder, "mask_3d")
            # Create list of images
            files = glob.glob(
                mask_folder + os.sep + "*" + "DAPI" + "*" + "_3Dmasks.png"
            )
            imgs = [mpimg.imread(files[0])[1500:3600, 500:4500]]

        print(f"$ Will plot: {files}")

        # Plots images
        show_plot(titles, imgs)

    elif datatype == "TRACES":
        # Create list of images
        tracing_folder = os.path.join(input_folder, "tracing")
        files = glob.glob(
            tracing_folder + os.sep + "*" + "KDtree" + "*" + "_XYZ" + "*" + ".png"
        )
        imgs = [mpimg.imread(x) for x in files]
        # crops png to get full and zoomed images
        # this img represent 200*200 micron-meters
        imgs = [x[70:1840, 170:1940] for x in imgs]
        scales = [200]
        imgs.append(imgs[0][1470:1770, 1390:1690])
        scales.append(200 * (1770 - 1470) / (1840 - 70))

        print(f"$ Will plot: {files}")

        # Plots images
        show_plot_traces(titles, imgs, scales)


def plot_matrix(input_folder, data_type="proximity"):
    # figure size in inches optional
    rcParams["figure.figsize"] = 15, 15

    tracing_folder = os.path.join(input_folder, "tracing")
    # Create list of images
    if data_type == "PWD":
        files = glob.glob(tracing_folder + os.sep + "*_PWDmatrixKDE.png")
    elif data_type == "proximity":
        files = glob.glob(tracing_folder + os.sep + "*HiMmatrix.png")
    elif data_type.split(",")[0] == "3D_alignments":
        reg_folder = os.path.join(input_folder, "register_local")
        files = glob.glob(
            reg_folder + os.sep + "*" + data_type.split(",")[1] + "*3Dalignments.png"
        )

    titles = [data_type]

    if len(files) > 0:
        img = mpimg.imread(files[0])
        show_plot(titles, [img])
