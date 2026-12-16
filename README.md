# LidarForFuel industrialization

This repo contains the code [lidarForFuel](https://github.com/oliviermartin7/LidarForFuel) written with R and developped by Olivier Martin : that code be re-written to accommodate specified changes to industralization.


## Content

Lidar-for-fuel aims to compute fuel metrics from airborne LiDAR data and map them at a large scale. 

The main workflow has three steps:
1. `fPCpretreatment()` has to match the `main_preprocessing.py` : normalizes the point cloud and adds sensor trajectory : in python, d has to match the 
   information.
2. `pad_metrics()` has to match the `main_pad_profile.py` : computes vertical plant area density (PAD) profiles.
3. `ffuelmetricsRast()` has to match the `main_fuel_metrics.py` : derives fuel metrics from the profiles.

Other package functions can help you estimate sensor trajectories, calculate fuel mass per area from leaf mass area and wood density, compare the result and filter point clouds.

![Illustration summarising the global approach!](img/workflow_fuel_metrics.png)

It's important to note that this diagram comes from code developed by INRAE.



# Installation / Usage

This library can be used in different ways:
* directly from sources: `make install` creates a mamba environment with the required dependencies
* installed with `pip` from pypi: ` pip install lidar_for_fuel`
* used in a docker container: see documentation [Dockerfile](Dockerfile)

## Project tree


* `.github/`: folder containing issue templates and GitHub Actions;
* `.vscode/`: folder containing a VS Code configuration for the project;
* `configs/`: folder containing YAML file to configure the code;
* `data/`: folder containing data for tests;
* `img/`: folder containing images;
* `lidar_for_fuel/`: folder contains the code;
* `scripts/`: folder contains examples for lauching the code;
* `tests/`: scripts and instructions for running tests;
* `README.md`: this file


# Dev / Build

## Contribute

Every time the code is changed, think of updating the version file: [lidar_for_fuel/_version.py](lidar_for_fuel/_version.py`)

Please log your changes in [CHANGELOG.md](CHANGELOG.md)

To lint the code automatically on commit, install the precommit hooks with ```make install-precommit```

## Tests

Create the conda environment: `make install`

Run unit tests: `make testing`

## Pip package

To generate a pip package and deploy it on pypi, use the [Makefile](Makefile) at the root of the repo:

* `make build`: build the library
* `make install`: update environment with mamba
* `make deploy` : deploy it on pypi

## Docker image

To build a docker image with the library installed: `make docker-build`

To test the docker image: `make docker-test`


# Contacts


| Nom      | Prénom  | mail                  | fonction |
| -------- | ------- | --------------------- | -------- |
| DUPAYS   | Malvina | malvina.dupays@ign.fr | DSI IGN  |
| VAUCHIER | Lea     | lea.vauchier@ign.fr   | DSI IGN  |
