#-------------------------------------------------------------------------------

#-------------------------------------------------------------------------------



"""
    pytrf SINEX combination routines at Normal Equation Level
"""



# External imports
#-----------------
import os
import sys
#import mkl
#mkl.set_num_threads(1)
import copy
import pickle
from tqdm import tqdm
import numpy as np
from scipy import sparse, linalg
from math import sqrt
import networkx as nx
from traceback import print_exc

# Internal imports
#-----------------
from pytrf import date, sinex, GENsinex
from pytrf.const import mas2rad, dera_dt
from pytrf.io import read_yaml, read_solns
from pytrf.math import invspd, pinvspd, trdot, xyz2enh
from pytrf.utils import record, earlier
from pytrf.config import get_agency


# Combination of SINEX at NEQ level
#----------------------------------
def combineNEQ(inputs, check_solns=True, return_neq=False, datum=None, crf_datum=None, update_sf=False, vce='correct', store_inputs=True, 
               reduce_trans=False, clear_neq=True, quiet=False, out=sys.stdout):

    """
    Combination of SINEX solutions at Normal Equation Level using common parameters

    Returns
    -------
    GENcomb : sinex instance
        Combined SINEX solution

    Parameters
    ----------
    inputs : str or list
        [File containing] list of input solutions
    """

    # Initialize combined SINEX
    GENcmb = GENsinex()

    # Init combination object with the first input
    GENcmb.N     = inputs[0].N.copy()
    GENcmb.b     = inputs[0].b.copy()
    GENcmb.x0    = inputs[0].x0.copy()
    GENcmb.npar  = inputs[0].npar
    GENcmb.param = inputs[0].param.copy()

    # Set index
    GENcmb.set_par_ind()

    # Loop over different input
    for snx in inputs[1:]:

        # Get common parameters to combine
        icmb, isnx = GENcmb.get_common_par(snx)

        # Index of non-common parameters in snx
        ksnx = np.setdiff1d(range(snx.npar), isnx)

        # Map new paramters in snx
        map       = np.empty(snx.npar, dtype=int)
        map[isnx] = icmb                         
        map[ksnx] = GENcmb.npar + np.arange(len(ksnx))

        # Create combine element with the good size
        npar  = GENcmb.npar + len(ksnx)
        N     = np.zeros((npar, npar))
        b     = np.zeros(npar)
        x0    = np.zeros(npar)

        N[:GENcmb.npar, :GENcmb.npar] = GENcmb.N
        N[np.ix_(map, map)] += snx.N

        b[:GENcmb.npar] = GENcmb.b
        b[map] += snx.b

        x0[:GENcmb.npar] = GENcmb.x0
        x0[map[ksnx]]   = snx.x0[ksnx]

        param = list(GENcmb.param) + [snx.param[i] for i in ksnx]

        # Update elements in GENcmb
        GENcmb.N     = N
        GENcmb.b     = b
        GENcmb.x0    = x0
        GENcmb.param = param
        GENcmb.npar  = npar

        GENcmb.set_par_ind()

        # todo : add sig0
        # todo : Update GENcmb.sta
        # update arguments

    return GENcmb

# Urs combiation procedure
#----------------------------------
def combineOrb(inputs, snxref): #to do: argument for weightening

    """
    Orbit Combination at Normal Equation Level (Hugentobler et al. - 2026)

    Returns
    -------
    cmbNpp : sinex instance
        Combined SINEX solution using orbit parameters as common parameters - orbit parameters
    cmbNrr : sinex instance
        Combined SINEX solution using orbit parameters as common parameters - satellite positions

    Parameters
    ----------
    inputs : list
        [File containing] list of input solutions, sinex instance : need to contain orbit parameters (not satellite positions)
    """

    # Preliminary test : check if sinex has orbital parameters (1 satellite)


    # STEP 1 - transform Npp to Nrr; orbit parameters to satellite positions
    neqNrr = []

    for snx in inputs : 
        snxNrr = snx.Npp2Nrr()
        neqNrr.append(snxNrr)

    # STEP 2 - change prior of all common parameters from ref
    snxref_Nrr   = snxref.Npp2Nrr()
    snxref_Nrr.x = snxref_Nrr.x0

    for snxNrr in neqNrr:
        snxNrr.prior2ref(snxref_Nrr)

    # STEP 3 - stack normal equation (common and non-common parameters)
    cmbNrr = combineNEQ(neqNrr)

    # STEP 4 - transform back to orbit positions
    cmbNpp = cmbNrr.Nrr2Npp(snxref)

    return (cmbNpp, cmbNrr)