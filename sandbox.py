#!/usr/bin/env python3

#####################################################################################
#                                                                                   #
#   sandbox.py                                                                      #
#                                                                                   #
#   This Python script acts as a REPL starter for MRI Image Reconstruction.         #
#   When 'sandbox.py' is run, it imports useful libraries (see below) and           #
#   imports useful functions and classes from this repository. It then loads        #
#   raw MRI data from specified directories, and finally, starts a Python REPL      #
#   so that the user can experiment without writing dedicated scripts.              #
#                                                                                   #
#   University of Michigan                                                          #
#   Christopher Louly - 2026                                                        #
#                                                                                   #
#####################################################################################



# IMPORTS
import torch
import code
import argparse
from pathlib import Path
import matplotlib.pyplot as plt

from obj.RawData import RawData
from obj.FSLViewer import FSLViewer
from obj.Smap import Smaps
from obj.helpers import *
from obj.plot import *
from recon import *
from smaps import *



# MESSAGES
welcome_msg = "\n\nMRI RECONSTRUCTION SANDBOX\n"
loading_msg = "Loading data (to list 'asldata')..."
no_data_msg = "No Data found!"
dat_fnd_msg = "Loaded a list of {} datasets to the variable 'asldata'"
def data_msg(y, i): return f"    asldata[{i}]    :    < Data: {tuple(y.data.shape)} , Traj: {tuple(y.traj.shape)} , Device: {str(y.device)} >    loaded from {str(y.dir)}"



# EXTRAS
#def who():

# def modules():
#     from types import ModuleType

#     for name, mod in vars().items():
#         if isinstance(mod, ModuleType):
#             print


# RUNSCRIPT
if __name__ == "__main__":
    # --- CLI ARGUMENTS --- #
    p = argparse.ArgumentParser(
        prog="sandbox",
        description="Non Uniform MRI Image Reconstruction Sandbox",
        usage="%(prog)s [options] [data_dir(s)]",
    )
    p.add_argument("data_dirs", type=Path, nargs="*", default=["."], help="Directory where the raw data is stored. (Default: current working directory)")
    args = p.parse_args()



    # --- BEGIN REPL SETUP --- #
    #   If we made it here, -h was not passed as a command line argument.
    #   Otherwise, the script would have terminated. Start with loading data.
    asldata = []
    print(welcome_msg)
    print(loading_msg)
    for dpth in args.data_dirs:
        try:
            # Try to load data from 'dpth'
            acur = RawData.from_dir(dpth)
        except OSError:
            # No data was found at directory 'dpth'
            # TODO: This shouldn't be an OSError, make it something else.
            #       Invalid path isnt handled propperly because of this.
            pass
        except ValueError:
            pass
        else:
            # Print some descriptors if we succesfully loaded from 'dpth'
            # and add the data to our list.
            print(data_msg(acur, len(asldata)))
            asldata += [acur]
    print()

    if len(asldata) == 0:
        print(no_data_msg)
    else:
        print(dat_fnd_msg.format(len(asldata)))

    # DELETE UNNECESSARY VARS
    del p, args, 

    # End with the Python REPL
    RawData.set_verbose(True)
    code.interact(local=locals(), banner="", exitmsg="")
