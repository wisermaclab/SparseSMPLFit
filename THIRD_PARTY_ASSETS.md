# Third-Party Models, Data, and Generated Artifacts

SparseSMPLFit distributions intentionally exclude model weights,
motion-capture datasets, and generated fit artifacts. Installing the Python
package does not grant rights to any third-party asset. Acquire each asset from
its official provider, accept its current terms, retain required notices, and
confirm that your intended use and redistribution are permitted.

This document is an inventory and onboarding guide, not legal advice.

## Body models and pose priors

### Base SMPL

Shape fitting, pose fitting, CMU conversion, and mesh rendering require licensed
base-SMPL model files. Register and obtain the appropriate files from the
[official SMPL site](https://smpl.is.tue.mpg.de/). Consult the provider's
current license and citation instructions rather than copying model files from
another project.

The default local layout is:

```text
models/smpl_models/smpl/SMPL_NEUTRAL.pkl
models/smpl_models/smpl/SMPL_MALE.pkl
models/smpl_models/smpl/SMPL_FEMALE.pkl
```

An alternate SMPL root can be passed with `--model-root`. SparseSMPLFit expects
a base-SMPL layout accepted by the installed `smplx` Python package.

Publications using SMPL should cite the current reference requested by the
provider. The foundational paper is:

> Matthew Loper, Naureen Mahmood, Javier Romero, Gerard Pons-Moll, and Michael
> J. Black. “SMPL: A Skinned Multi-Person Linear Model.” ACM Transactions on
> Graphics 34(6), 2015. https://doi.org/10.1145/2816795.2818013

### VPoser

Profile-driven pose fitting requires a compatible VPoser checkpoint. The
default path targets the VPoser v1 checkpoint used by this implementation:

```text
models/vposer_v1_0/snapshots/TR00_E096.pt
```

Obtain VPoser through the official
[SMPL-X downloads](https://smpl-x.is.tue.mpg.de/) and follow the
[`human_body_prior` project](https://github.com/nghorbani/human_body_prior) for
its software and loading guidance. Use `--vposer-checkpoint` for an alternate
location. Checkpoint redistribution is governed by its provider's terms.

The VPoser project asks users to cite the SMPL-X/SMPLify-X paper:

> Georgios Pavlakos, Vasileios Choutas, Nima Ghorbani, Timo Bolkart, Ahmed A.
> A. Osman, Dimitrios Tzionas, and Michael J. Black. “Expressive Body Capture:
> 3D Hands, Face, and Body from a Single Image.” CVPR, 2019.

VPoser checkpoints are trained on AMASS motion. Follow AMASS's citation terms
when they apply; the reference paper is:

> Naureen Mahmood, Nima Ghorbani, Nikolaus F. Troje, Gerard Pons-Moll, and
> Michael J. Black. “AMASS: Archive of Motion Capture as Surface Shapes.” ICCV,
> 2019. https://arxiv.org/abs/1904.03278

The direct CMU ASF/AMC converter does not use VPoser.

### MoSh++ marker attachment layout

Optional CMU C3D surface-shape refinement needs MoSh++'s reviewed marker-to-
vertex table. That file and the MoSh++ package are not distributed or required
by SparseSMPLFit. After accepting the upstream non-commercial research license,
users may place the single `marker_vids.py` file at
`models/moshpp/marker_vids.py`; installing MoSh++ is unnecessary for that
layout. The following commands pin the upstream revision so the attachment
table cannot change silently:

```bash
mkdir -p models/moshpp
curl -L https://raw.githubusercontent.com/nghorbani/moshpp/6599a2d7dde7baab67ef9d859c967c14c4e7badc/src/moshpp/marker_layout/marker_vids.py \
  -o models/moshpp/marker_vids.py
curl -L https://raw.githubusercontent.com/nghorbani/moshpp/6599a2d7dde7baab67ef9d859c967c14c4e7badc/LICENSE \
  -o models/moshpp/LICENSE
```

The expected SHA-256 values are
`e259e0d7b45f83b11877cb5329958f6e3a55ee7e909498ba3e7deaff27279ec8` for
`marker_vids.py` and
`b76a88cd529f2d6654e029f1cdb5c6165a3a56197ae37889d85f79077d4b4db4` for
the license. The `models/` directory is excluded from version control and
package builds.

## Motion-capture and skeleton datasets

Input datasets are not Python-package dependencies. Keep them outside release
artifacts unless their terms explicitly permit redistribution.

### CMU Graphics Lab Motion Capture Database

Obtain CMU ASF/AMC/C3D files from the
[official CMU Motion Capture Database](https://mocap.cs.cmu.edu/). Follow the
site's current use, redistribution, citation, and acknowledgment guidance. The
site requests acknowledgment that the data came from `mocap.cs.cmu.edu` and
that the database was created with NSF EIA-0196217 funding.

SparseSMPLFit's example path convention is:

```text
data/CMU/walking straight/105.asf
data/CMU/walking straight/105_02.amc.txt
data/CMU/walking straight/105_02.c3d
```

The package does not download these files.

### RT-Pose

The RT-Pose publisher labels the dataset `CC BY-NC-SA 4.0`. Redistribution and
adaptation require attribution, a license link, an indication of changes,
noncommercial use, and ShareAlike terms. SparseSMPLFit does not redistribute
RT-Pose files or derivatives. Acquire them from the publisher and retain the
applicable license, attribution, provenance, and modification notices for any
derivatives you create. Privacy processing and format conversion do not change
the source dataset's license terms.

Source: [RT-Pose on Hugging Face](https://huggingface.co/datasets/uwipl/RT-Pose)

### mmRadPose/HSS

The built-in profiles describe expected joint order, coordinates, and metadata,
but do not grant access to or redistribution rights for the corresponding
datasets. Acquire data from the provider associated with your dataset version,
record that version and its provenance, and follow its license and citation
instructions. Do not assume that a small sample may be republished merely
because a loader or profile is included here.

## Python and JavaScript dependencies

Python dependencies installed from package indexes retain their own licenses.
Inspect their installed metadata and source distributions when preparing a
software bill of materials. The optional notebook installs ipympl from the
package index; no copy of its JavaScript frontend is vendored here.

## Generated outputs

NPZ files, diagnostic images, rendered meshes, and videos may be derived from
licensed body models and third-party motion data. Before publishing or
redistributing an output, review the terms for every source model and dataset,
remove private source paths or metadata when appropriate, and include required
citations and acknowledgments.

Recommended provenance to retain alongside a result includes:

- SparseSMPLFit version and command line;
- profile name plus an immutable copy or hash;
- SMPL model and VPoser checkpoint versions/hashes;
- source dataset, subject, sequence, and frame identifiers;
- coordinate transforms, frame rate, gender source, and fitting settings;
- all applicable license notices and citations.
