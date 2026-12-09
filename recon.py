#!/usr/bin/env python3

#####################################################################################
#                                                                                   #
#   End to end non-uniform MRI image reconstruction function/script.                #
#                                                                                   #
#   Exports:                                                                        #
#       recon(): An enx to end image reconstruction pipeline that handles data      #
#       import, preprocessing steps, image reconstruction, and storing the          #
#       resulting images.                                                           #
#                                                                                   #
#   University of Michigan                                                          #
#   Christopher Louly - 2026                                                        #
#                                                                                   #
#####################################################################################



# IMPORTS
import torch
import argparse
from torch import Tensor
from torch.types import Device
from pathlib import Path
from numbers import Number
from typing import Literal
from collections.abc import Iterable
from copy import copy

from obj.RawData import RawData
from obj.FSLViewer import FSLViewer
from obj.Smap import Smaps
from obj.helpers import *
from decs import *

# EXPORTS
__all__ = ["recon"]



# DEFULAT COMMAND LINE ARGUMENTS
#   Modify these values to change the default behavior of this file
#   when ran as a SCRIPT. This class has no effect on recon() when called
#   from another file.
class DEFAULTS:    
    data_dir        = Path.cwd()
    smaps           = None
    niter           = 500
    reg             = 1.
    regtype         = "l2"
    coilwise        = False
    resfac          = 1
    ccfac           = 1
    mean            = False
    frames          = None
    views           = None
    initial_clip    = 50
    k0correct       = 0
    aqdel           = 0
    verbose         = True
    name            = "img"
    save_sub        = False
    device          = None

# Allowed Regularization Types
RTYPES = ("l2", "l1", "tv")



# STAND-ALONE IMAGE RECONSTRUCTION FUNCTION
@timed
@validate
def recon(
    y: RawData | str | Path | None = None,
    smaps: Tensor | str | Path | None = None,
    niter: int = 500,
    reg: Number = 0.,
    regtype: Literal["l1", "l2", "tv"] = "l2",
    coilwise: bool = False,
    resfac: Number = 1.,
    ccfac: Number = 1.,
    mean: bool = False,
    frames: Iterable[int] | None = None,
    views: Iterable[int] | None = None,
    initial_clip: int = 50,
    k0correct: int = 0,
    aqdel: int = 0,
    verbose: bool = True,
    name: str | None = None,
    save_sub: bool = False,
    device: Device | None = None,
) -> Tensor:
    r"""
        Standalone Image Reconstruction Function.  TODO: Make this more descriptive

        Inputs:
            - y:            RawData object, a string or pathlib.Path object. This is the path where the data to be reconstructed lives.
                            If None is passed, the current working directory is used instead. Default is None (read from cwd)
            - smaps:        Coil Sensetivity Maps. If a torch.Tensor is passed, this function will use it as the sensetivity maps (TODO: smap dims).
                            If a string or a pathlib.Path is passed, we try to load the sensetivity maps from that path. If None is passed, we do
                            a coil sum reconstruction instead of SENSE.
            - niter:        Number of iterations for the conjugate gradient descent reconstruction algorithm. Default is 500 iterations.
            - reg:          Regularization strength. Default is 0 (no regularization)
            - regtype:      Type of regularizer to use:
                                - "l2": l2 norm regularization (Default)
                                - "l1": l1 norm regularization (TODO: Not yet implemented)
                                - "tv": Total Variation regularization (TODO: Not yet implemented)
            - coilwise:     Reconstruct individual coil images. If coilwise == True, the value of smaps is ignored, and this is no longer a SENSE
                            reconstruction). Default is False.
            - resfac:       Image space resolution upsampling factor. Default is 1 (No resolution scaling)
            - ccfac:        Coil compression factor (i.e. ccfac = 4 will compressed data to 1/4 of the channels). Default is 1 (No coil compression)
            - mean:         Pool all frames into one 'mean image' instead of reconstructing individual frames. Default is False 
            - frames:       Frame indices to be reconstructed. Default is None (All frames will be reconstructed)
            - views:        View indices to be reconstructed. Default is None (All views will be reconstructed)
            - initial_clip: Number of Kspace samples to remove from the beginning of each echo (they can get corrupted sometimes). Default is 50.
            - k0correct:    kspace sample scaling. scale each of the FIDs (views) according to the mean signal
                            in the navigator segment (redundant points collected in the center of k space)
                                - 0:    Do nothing. (Default)
                                - 1:    Use the complex mean of the navigator segment
                                - 2:    Use only the phase of the segments.
            - aqdel:        Adjust acquisition delay by shifting the readout by aqdel points in time (it will result in losing aqdel data points 
                            per view). Default is 0
            - verbose:      Flag to print status messages while the reconstruction runs. Default is True.
            - name:         Filename for saving the reconstructed images. If this field is None, the images will not be saved, only returned.
                            If name is 'img' we would get 'img_mag.nii.gz' (magnitude image) and 'img_ang.nii.gz' (phase image) 
                            saved to the cwd.
            - save_sub:     Flag to save the subtraction of the even and odd frames. Default is False, and if True and name is None, the True input is 
                            ignored. This will save the subtraction images as '{name}_sub_mag.nii.gz' and '{name}_sub_ang.nii.gz'.
            - device:       Device on which the bulk of the computation will be performed. If device is None, the best available device will be chosen.

        Returns:
            - x:    Reconstructed Image. This will be a complex torch.Tensor of shape [nf, nx, ny, nz]

        Saves:
            - Images [if name is not None]
                - {name}_mag.nii.gz    Magnitude Coil Images
                - {name}_ang.nii.gz    Phase Coil Images
            - Subtraction Images [if save_sub and name is not None]
                - {name}_sub_mag.nii.gz    Magnitude Coil Images
                - {name}_sub_ang.nii.gz    Phase Coil Images

        Usage: TODO

    """
    # --- Validate Inputs --- #
    if niter < 1:
        raise ValueError("niter must be positive")
    if reg < 0:
        raise ValueError("reg must be non-negative")
    if regtype not in ("l1", "l2", "tv"):
        raise ValueError("regtype must be one of 'l1', 'l2', 'tv'")
    if regtype != "l2":
        # TODO: Implement "l1" and "tv"
        raise NotImplementedError(f"regtype='{regtype}' is not implemented yet")
    if resfac <= 0:
        raise ValueError("resfac must be positive")
    if ccfac <= 0:
        raise ValueError("ccfac must be positive")
    if initial_clip < 0:
        raise ValueError("initial_clip must be non-negative")
    if k0correct not in (0, 1, 2):
        raise ValueError("k0correct must be an integer (either 0, 1, or 2)")


    # --- Clean Inputs --- #
    if device is None:
        # No device given, we choose the best one.
        device = best_available_device(verbose)
    else:
        # Cast it as an actual torch device, not string or int
        device = torch.device(device)

    if coilwise or smaps is None:
        # If we're reconstructing coilwise, we are NOT doing a SENSE recon
        # so we throw away the smaps (or possibly the directory in which they live)
        #
        # Or, we aren't reconstructing coil images and we also dont have a sensetivity map
        # in which case we do this and the reconstruction will give us a mean coil image.
        smaps = None
    elif smaps is not None and isinstance(smaps, Tensor):
        # Just putting out sensetivity maps in this wrapper class (Smaps) that handles
        # finding and storing the matrix of virtual coil basis vecotrs.
        smaps = Smaps._from_tensors(smaps, None)
    else:
        # If we get here, smaps has to be a filepath, so we load in the sensetivity maps
        smaps = Path(smaps) if not isinstance(smaps, Path) else smaps
        smaps = Smaps.load(smaps, cdim=0, dtype=torch.complex64, device="cpu")

    
    # --- Load Data --- #
    # y.data: Tensor [ns, ne, nf, nc]
    # y.traj: Tensor [ns, ne, nf, 3]
    RawData.set_verbose(verbose)
    if not isinstance(y, RawData):
        # Load data if we weren't given a RawData Object
        y = RawData.from_dir(y)
    else:
        y = copy(y)

    # Choose Frames to reconstruct
    if frames is not None:
        y = y.retain(dim=2, ret=frames)

    # Choose Views to reconstruct
    if views is not None:
        y = y.retain(dim=1, ret=views)

    # Clip off some of the first kspace samples
    # k0 correction and aquisition delay
    y = y.initial_clip(initial_clip).aqdel(aqdel).k0correct(k0correct)

    # Coil Compression
    if smaps is not None:
        smaps = smaps.compress(ccfac)
        y = y.coil_compress(smaps)

    # Mean Image
    if mean:
        y = y.flatten(1, 2).unsqueeze(2)

    # Coil Images
    if coilwise:
        y = y.coilwise()


    # --- Reconstruction --- #
    if smaps is None:
        smaps = torch.ones((y.nc,)+tuple(y.matsize), device=y.device, dtype=y._data_type)
        smaps = Smaps._from_tensors(smaps, None)

    y = y.set_mirt_shape()
    w = y.get_dcf(device=device)    

    x, _ = y.recon_CGSENSE(smaps, reg, w, device, niter, batchmode=True)

    if name is not None:
        viewer = FSLViewer(halted=True, save_dir=Path.cwd())
        viewer.add_complex(x, name, tdim=0)

        if save_sub:
            sub = x[0::2, ...] - x[1::2, ...]
            viewer.add_complex(sub, name + "_sub", tdim=0)

    return x



# If we RAN this file, not imported it.
if __name__ == "__main__":
    # ARGUMENT PARSER
    p = argparse.ArgumentParser(
        prog="recon",
        description="Non Uniform MRI Image Reconstruction.",
        usage="%(prog)s [options] [data_dir] [sense_map_path]",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        add_help=False
    )

    # POSITIONAL ARGUMENTS
    p.add_argument("data_dir", type=Path, nargs="?", default=DEFAULTS.data_dir, help="Directory where the raw data is stored.")
    p.add_argument("sense_map_path", type=Path, nargs="?", default=DEFAULTS.smaps, help="Path to sensitivity maps to be used in reconstruction. If nothing is passed, this program looks for 'smaps.py' in the current working directory")

    # RECONSTRUCTION ARGUMENTS
    rec_g = p.add_argument_group("Reconstruction")
    rec_g.add_argument("-n", "--num_iter", type=int, default=DEFAULTS.niter, help="Maximum number of conjugate gradient iterations.")
    rec_g.add_argument("--res", type=float, default=DEFAULTS.resfac, help="Resolution oversampling factor.")
    rec_g.add_argument("--cc", type=float, default=DEFAULTS.ccfac, help="Coil compression factor.")

    # REGULARIZATION ARGUMENTS
    reg_g = rec_g.add_mutually_exclusive_group()
    [reg_g.add_argument(f"--{rt}", dest=rt, type=float, metavar="STRENGTH", default=(DEFAULTS.reg if rt == DEFAULTS.regtype else None), help=f"Use {rt.upper()} regularization with the specified strength.") for rt in RTYPES]

    # PRE-PROCESSING ARGUMENTS
    prp_g = p.add_argument_group("Pre-Processing")
    prp_g.add_argument("-i", "--initial_clip", type=int, default=DEFAULTS.initial_clip, help="Number of initial samples to clip from each FID.")
    prp_g.add_argument("-k", "--k0correct", type=int, choices=(0, 1, 2), default=DEFAULTS.k0correct, help="FID scaling (0: none, 1: amplitude scaling, 2: phase-only scaling).")
    prp_g.add_argument("-a", "--aqdel", type=float, default=DEFAULTS.aqdel, help="Acquisition delay compensation.")

    # DATA SELECTION ARGUMENTS
    dsl_g = p.add_argument_group("Data Selection")
    dsl_g.add_argument("-c", "--coilwise", action="store_true", default=DEFAULTS.coilwise, help="Reconstruct individual coil images. All frames are pooled.")
    dsl_g.add_argument("-m", "--mean", action="store_true", default=DEFAULTS.mean, help="Pool all frames together into a mean image.")
    dsl_g.add_argument("-f", "--frames", type=int, nargs="+", default=DEFAULTS.frames, help="Frames to reconstruct.")
    dsl_g.add_argument("-v", "--views", type=int, nargs="+", default=DEFAULTS.views, help="Views to use in reconstruction.")

    # OUTPUT ARGUMENTS
    out_g = p.add_argument_group("Output")
    out_g.add_argument("-N", "--name", type=str, default=DEFAULTS.name, help="Name for reconstructed image file.")
    out_g.add_argument("-sub", "--save_sub", action="store_true", dest="save_sub", default=DEFAULTS.save_sub, help="Save subpraction images too")
    out_g.add_argument("-s", "--silent", action="store_false", dest="verbose", default=DEFAULTS.verbose, help="Do not print to stdout.")

    # OTHER ARGUMENTS
    oth_g = p.add_argument_group("Other")
    oth_g.add_argument("-d", "--device", type=str, default=DEFAULTS.device, help="Torch device (e.g. cpu, cuda, cuda:0).")
    oth_g.add_argument("-h", "--help", action="help", help="Show this help message and exit.")

    # PARSE ARGUMENTS
    args = p.parse_args()
    rt, rv = next((rt, getattr(args, rt, None)) for rt in RTYPES if getattr(args, rt, None) is not None)
    args.regtype = rt
    args.reg = rv

    # RUN THE RECONSTRUCTION
    recon(
        args.data_dir,
        args.sense_map_path,
        args.num_iter,
        args.reg,
        args.regtype,
        args.coilwise,
        args.res,
        args.cc,
        args.mean,
        args.frames,
        args.views,
        args.initial_clip,
        args.k0correct,
        args.aqdel,
        args.verbose,
        args.name,
        args.save_sub,
        args.device,
    )
