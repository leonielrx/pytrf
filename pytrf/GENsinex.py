"""
    Class for reading, writing and manipulating GENESIS solution SINEX files
    Child class of the SINEX class

    Léonie Leroux - 07/07/26
"""

# External imports
#-----------------
import os
import sys
import re
import gzip
import unlzw3
from pathlib import Path
from io import StringIO

#import mkl
#mkl.set_num_threads(1)
import copy
import pickle
from math import pi, sqrt, cos, sin, acos, exp, log
import numpy as np
from scipy import sparse
from scipy.linalg import block_diag
import matplotlib.pyplot as pp
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# Internal imports
#-----------------
from pytrf import date
from pytrf import sinex
from pytrf.math import cart2geo, xyz2enh, invspd, cholesky, cholsolve, cov2corr
from pytrf.io import get_sitelog, read_sitelog
from pytrf.utils import record, isfloat, earlier, station_map
from pytrf.const import default_domes, ae, mas2rad, ms2rad, dera_dt



# sinex class
#------------
class GENsinex(sinex):
  
    """
    Class for reading, writing, manipulating GENESIS solutions SINEX files

    A sinex instance is initialized one of the following ways:
    
        snx = sinex.read(sinex_file)
        snx = sinex.load(pickle_file)

    These methods are overwritting from the sinex class

    Once initialized, each GENsinex instance can have the same attribut than sinex instance, plus specific attibut :

        ----------- Original attribut -----------
        file     : Original file name
        version  : SINEX format version
        agency   : Agency
        t        : File creation date
        start    : Data start time
        end      : Data end time
        tech     : Technique(s) code
        npar     : Number of parameters
        const    : Constraint code
        content  : Parameter types
        ref      : Content of FILE/REFERENCE block
        comment  : Content of FILE/COMMENT block
        input    : Content of INPUT/HISTORY and INPUT/FILES blocks
        acks     : Content of INPUT/ACKNOWLEDGEMENTS block
        stats    : Content of SOLUTION/STATISTICS block
        sta      : List of stations with their metadata (content of SITE/ID, SITE/RECEIVER, SITE/ANTENNA, SITE/ECCENTRICITY and SOLUTION/EPOCHS blocks)
        rs       : List of radiosources
        param    : List of parameters
        x        : Estimated parameter values
        sig      : Estimated parameter sigmas
        x0       : A priori parameter values
        sig0     : A priori parameter sigmas
        Q        : Covariance matrix of estimated parameters
        N        : Normal matrix of observations
        b        : Right-hand side of normal equation
        Nc       : Normal matrix of constraints

        ----------- GENsinex specific attribut -----------
        sat      : Satellite informations
        sat_id   : Id of the satellite (GINS)
        orb_param: List of orbital parameters (type)
        sat_pos  : Array of satellite position (n lines and 3 columns X Y Z)
        r0       : A priori orbite positions ; orbite positions are not estimated in the solution, then a priori positions are not contained in the x0 vector
        r0_reft  : Reference time associated to r0
        C        : Matrix of partial derivatives arising from the variational equations 
        C_reft   : Reference time associated to position
        H        : Transition matrix to convert orbital parameters to satellite positions 


        ----------- AJOUT ----------- ##à voir si on les garde/ modifie
        r0_tdd   : Associated date for each r0 position/velocity, in decimal day
        r0_tsnx  : Associated date for each r0 position/velocity, in tsnx date format
        C_tdd    : Associated date for each partial derivate, in decimal day
        C_tsnx   : Associated date for each partial derivate, in tsnx date format

    Each GENsinex instance inherite the methods from the sinex class, but also has specific ones :

        ----------- Inherited methods -----------
        clean_prior()      : Make a priori information consistent with set of estimated parameters
        clean_sta()        : Clean station list (remove stations and solns that do not correspond to parameters)
        clean_rs()         : Clean radiosource list (remove radiosources that do not correspond to parameters)
        sort_params()      : Sort parameters
        set_par_ind()      : Set indices of parameter categories
        write()            : Write sinex instance into SINEX file
        dump()             : Dump sinex instance into pickle file
        copy()             : Copy sinex instance
        check_staid()      : Check station PT codes and DOMES numbers
        check_solns()      : Check solution numbers (solns) in an "instantaneous" solution
        check_epochs()     : Check parameter reference epochs and SOLUTION/EPOCHS block in an "instantaneous" solution
        check_metadata()   : Check receivers, antennas and eccentricities against site logs
        get_par_ind()      : Get indices of parameters of specified types
        get_sta_ind()      : Get indices of coordinates of specified station
        get_vel_ind()      : Get indices of velocities of specified station
        get_rs_ind()       : Get indices of coordinates of specified radiosources
        get_common_par()   : Get indices of common parameters between two solutions
        get_common_sta()   : Get indices of common station positions between two solutions
        get_common_vel()   : Get indices of common station velocities between two solutions
        get_common_rs()    : Get indices of common radiosource coordinates between two solutions
        get_xyz()          : Get cartesian coordinates of specified stations
        get_plh()          : Get geographical coordinates of specified stations
        get_lonlat()       : Get longitudes and latitudes of specified stations
        get_sigenh()       : Get ENH formal errors of specified stations
        get_core_sta()     : Get list of available core RF stations
        helmert_partials() : Get partial derivative matrix of Helmert parameters
        del_ind()          : Delete (reduce) parameters with specified indices
        del_params()       : Delete (reduce) parameters of specified types
        del_unknown_par()  : Delete parameters that are not supported by snxcomb
        del_helmerts()     : Reduce origin, scale and/or orientation information in a normal equation
        del_sta()          : Delete (reduce) specified stations
        del_rs()           : Delete (reduce) specified radiosources
        del_duplicates()   : Delete (reduce) solution numbers (solns) if there are many of them in an "instantaneous" solution
        keep_sta()         : Keep specified stations - Delete (reduce) other stations
        keep_rs()          : Keep specified radiosources - Delete (reduce) other radiosources
        trim_params()      : Delete (reduce) parameters that do not belong to period of interest
        trim_solns()       : Delete (reduce) solns that are not relevant for specified date
        trim_metadata()    : Delete metadata that are not relevant for specified period
        unconstrain()      : Recover unconstrained normal equation
        clear_const()      : Clear constraints
        fix_ind()          : Fix parameters with specified indices in a normal equation
        fix_params()       : Fix parameters of specified types in a normal equation
        setup_gc()         : Set up geocenter coordinates in a normal equation
        prior2ref()        : Set a priori parameter values to reference values
        add_mc()           : Add NNR, NNT and/or NNS constraints to normal matrix of constraints
        add_dvc()          : Add equality constraints between successive velocities to normal matrix of constraints
        neqinv()           : Invert normal equation
        compare()          : Helmert comparison between two solutions
        get_outliers()     : Get list of outliers from Helmert comparison or combination
        compare_iter()     : Iterative Helmert comparison between two solutions
        propagate()        : Propagate station positions to specified date
        get_psd()          : Compute post-seismic deformation of given station at given date
        add_psd()          : Add or remove post-seismic deformation models to a solution
        get_seas()         : Compute seasonal signal of given station at given date
        add_seas()         : Add seasonal signals to a solution
        calib_lod()        : Calibrate LOD estimates wrt reference series        
        map()              : Draw station map
        map_res()          : Draw station position residual map
        print_table()      : Print table of parameters
        print_coord()      : Print table of (instantaneous) station positions
        split()            : Split sinex instance into station-specific instances

        ----------- GENsinex specific methods -----------
        # read()             : overwrited method to read and load GENsinex instance from a sinex file
        # load()             : overwrited method to read and load GENsinex instance from a pickle file
        copy()             : overwrited method to copy GENsinex instance
        compute_H()        : compute H matrix (with C matrix)
        compute_C()        : compute C matrix (with H matrix)
        chg_prior()        : change a priori orbite positions
        compute_orb()      : compute orbite tabular positions
        orb_transfo()      : transforme orbital parameters (one parametrization to another)
        # p2r()              : transform orbite parameters into satellite positions (without going through NEQ)
        # r2p()              : transform satellite positions into orbite parameters (without going through NEQ)
        
    """

    # Initialize a sinex instance
    #----------------------------
    def __init__(GENsnx):
      
        """
        Initialize a GENsinex instance

        Returns
        -------
        GENsnx : GENsinex instance
        
        """

        super().__init__()  # initialise les attributs de la mère

        GENsnx.orb_param = None
        GENsnx.sat_pos   = None
        
        GENsnx.sat       = None
        GENsnx.sat_id    = None

        GENsnx.r0        = None ##array (n,6) : X, Y, Z, VX, VY, VZ
        GENsnx.r0_reft   = None
        GENsnx.r0_tdd    = None
        GENsnx.r0_tsnx   = None

        GENsnx.C      = None
        GENsnx.C_reft = None
        GENsnx.C_tdd  = None
        GENsnx.C_tsnx = None
        GENsnx.H      = None

        GENsnx.iorbp     = []
        GENsnx.ispos     = []
        
    # Copy GENsinex instance
    #----------------------------
    def copy(GENsnx, dont_copy=[]):
    
        """
        Copy sinex instance

        Returns
        -------
        snx2 : sinex instance

        Parameters
        ----------
        dont_copy : list
            List of keywords to indicate which attributes should not be copied.
            dont_copy can include the following keywords:
                - 'matrices' in order not to copy matrices
                - 'apriori' in order not to copy a priori information
                - 'comments' in order not to copy all "comment" blocks
        
        """
    
        # Initialize new sinex instance
        GENsnx2 = GENsinex()

        # Copy 1st line attributes
        GENsnx2.file = GENsnx.file
        GENsnx2.version = GENsnx.version
        GENsnx2.agency = GENsnx.agency
        GENsnx2.t = GENsnx.t
        GENsnx2.start = GENsnx.start
        GENsnx2.end = GENsnx.end
        GENsnx2.tech = GENsnx.tech
        GENsnx2.npar = GENsnx.npar
        GENsnx2.const = GENsnx.const
        GENsnx2.content = GENsnx.content
        
        # Copy comment blocks if needed
        if not('comments' in dont_copy):
            GENsnx2.ref = copy.deepcopy(GENsnx.ref)
            GENsnx2.comment = copy.deepcopy(GENsnx.comment)
            GENsnx2.input = copy.deepcopy(GENsnx.input)
            GENsnx2.acks = copy.deepcopy(GENsnx.acks)

        # Copy lists of stations, radiosources, ground antenna PCOs and parameters
        GENsnx2.sta = copy.deepcopy(GENsnx.sta)
        GENsnx2.rs = copy.deepcopy(GENsnx.rs)
        GENsnx2.sat = copy.deepcopy(GENsnx.sat) ##MOD-LL
        GENsnx2.sat_id = copy.deepcopy(GENsnx.sat_id) ##MOD-LL
        GENsnx2.orb_param = copy.deepcopy(GENsnx.orb_param) ##MOD-LL
        GENsnx2.gpspco = copy.deepcopy(GENsnx.gpspco)
        GENsnx2.galpco = copy.deepcopy(GENsnx.galpco)
        GENsnx2.param = copy.deepcopy(GENsnx.param)
        GENsnx2.x = copy.deepcopy(GENsnx.x)
        GENsnx2.sig = copy.deepcopy(GENsnx.sig)

        # Copy a priori information if needed
        if not('apriori' in dont_copy):
            GENsnx2.x0 = copy.deepcopy(GENsnx.x0)
            GENsnx2.sig0 = copy.deepcopy(GENsnx.sig0)
            GENsnx2.Nc = copy.deepcopy(GENsnx.Nc)
        
        # Copy matrices if needed
        if not('matrices' in dont_copy):
            GENsnx2.Q = copy.deepcopy(GENsnx.Q)
            GENsnx2.b = copy.deepcopy(GENsnx.b)
            GENsnx2.N = copy.deepcopy(GENsnx.N)

        # Copy elements relative to Urs method if needed ##MOD-LL
        if not('orbital elements' in dont_copy): ##MOD-LL
            GENsnx2.C = copy.deepcopy(GENsnx.C) ##MOD-LL
            GENsnx2.C_reft = copy.deepcopy(GENsnx.C_reft) ##MOD-LL
            GENsnx2.C_tdd  = copy.deepcopy(GENsnx.C_tdd)  ##MOD-LL
            GENsnx2.C_tsnx = copy.deepcopy(GENsnx.C_tsnx) ##MOD-LL

            GENsnx2.H = copy.deepcopy(GENsnx.H) ##MOD-LL
            
            GENsnx2.r0        = copy.deepcopy(GENsnx.r0) ##MOD-LL
            GENsnx2.r0_reft   = copy.deepcopy(GENsnx.r0_reft) ##MOD-LL
            GENsnx2.r0_tdd    = copy.deepcopy(GENsnx.r0_tdd) ##MOD-LL
            GENsnx2.r0_tsnx   = copy.deepcopy(GENsnx.r0_tsnx) ##MOD-LL

            GENsnx2.sat_pos   = copy.deepcopy(GENsnx.sat_pos) ##MOD-LL

        # Copy statistics
        GENsnx2.stats = GENsnx.stats
        
        # Copy parameter indices
        GENsnx2.ix = GENsnx.ix.copy()
        GENsnx2.iv = GENsnx.iv.copy()
        GENsnx2.ipsd = GENsnx.ipsd.copy()
        GENsnx2.iseas = GENsnx.iseas.copy()
        GENsnx2.irs = GENsnx.irs.copy()
        GENsnx2.ixpo = GENsnx.ixpo.copy()
        GENsnx2.ixpor = GENsnx.ixpor.copy()
        GENsnx2.iypo = GENsnx.iypo.copy()
        GENsnx2.iypor = GENsnx.iypor.copy()
        GENsnx2.iut = GENsnx.iut.copy()
        GENsnx2.ilod = GENsnx.ilod.copy()
        GENsnx2.inutx = GENsnx.inutx.copy()
        GENsnx2.inuty = GENsnx.inuty.copy()
        GENsnx2.igc = GENsnx.igc.copy()
        GENsnx2.isc = GENsnx.isc.copy()
        GENsnx2.isatax = GENsnx.isatax.copy()
        GENsnx2.isatay = GENsnx.isatay.copy()
        GENsnx2.isataz = GENsnx.isataz.copy()
        GENsnx2.iR = GENsnx.iR.copy()
        GENsnx2.iS = GENsnx.iS.copy()
        GENsnx2.iT = GENsnx.iT.copy()
        GENsnx2.iA = GENsnx.iA.copy()
        GENsnx2.itrans = GENsnx.itrans.copy()
        GENsnx2.idR = GENsnx.idR.copy()
        GENsnx2.idS = GENsnx.idS.copy()
        GENsnx2.idT = GENsnx.idT.copy()
        GENsnx2.idtrans = GENsnx.idtrans.copy()
        GENsnx2.iorbp = GENsnx.iorbp.copy() ##MOD-LL
        GENsnx2.ispos = GENsnx.ispos.copy() ##MOD-LL


        return GENsnx2
    
    # Set indices of parameter categories
    #------------------------------------
    def set_par_ind(GENsnx):

        """
        Set indices of parameter categories
        over-writting previous function for sinex instance to set index of orbital elements

        Parameters
        ----------
        GENsnx : GENsinew instance

        """

        # Call the first function
        super().set_par_ind()

        # Add idx of orbital parameters
        if (GENsnx.npar > 0):
            types = np.array([p.type for p in GENsnx.param])
            GENsnx.iorbp = np.nonzero(np.char.startswith(types, "OP"))[0].tolist() ##type for orbital parameter : OPXXXX, with XXXX name of the satellite
            GENsnx.ispos = np.nonzero(np.char.startswith(types, "SP"))[0].tolist() ##SPOS-X, SPOS-Y, SPOS-Z

        else:
            GENsnx.iorbp = []
            GENsnx.ispos = []


    # Set indices of parameter categories
    #------------------------------------
    def get_common_par(GENsnx, ref):

        """
        Get indices of common parameters between two solutions
        over-writting previous function for sinex instance to get common orbital elements or satellite position

        Parameters
        ----------
        GENsnx : GENsinew instance

        """
        
        # Get list from the fonction in the sinex class
        isnx, iref = super().get_common_par(ref)

        # Common orbital parameters
        ksnx = [p.code+p.type+p.tref for p in [GENsnx.param[i] for i in GENsnx.iorbp]] ##type to get common satellite
        kref = [p.code+p.type+p.tref for p in [ref.param[i] for i in ref.iorbp]]

        for i in range(len(ksnx)):
            if (ksnx[i] in kref):
                j = kref.index(ksnx[i])
                isnx.append(GENsnx.iorbp[i])
                iref.append(ref.iorbp[j])

        # Common satellite positions
        ksnx = [p.code+p.type+p.tref for p in [GENsnx.param[i] for i in GENsnx.ispos]] ##type to get common satellite
        kref = [p.code+p.type+p.tref for p in [ref.param[i] for i in ref.ispos]]

        for i in range(len(ksnx)):
            if (ksnx[i] in kref):
                j = kref.index(ksnx[i])
                isnx.append(GENsnx.ispos[i])
                iref.append(ref.ispos[j])

        isnx.sort()
        iref.sort()

        return (isnx, iref)


    # Set orbital parameters
    #------------------------------------
    def set_orbp(GENsnx):

        """
        Reorganize the different parameters to put orbital parameters first

        Parameters
        ----------
        GENsnx : GENsinew instance

        """

        # Get orbital parameters index
        npar  = GENsnx.npar
        iorbp = GENsnx.iorbp 

        # Set new index
        diff1d    = np.setdiff1d(np.arange(npar), iorbp)
        new_idx   = np.concatenate([iorbp, diff1d])

        # Reorganize parameters and normal equation
        if GENsnx.param is not None:
            GENsnx.param = [GENsnx.param[i] for i in new_idx]

        if GENsnx.N is not None: 
            GENsnx.N  = GENsnx.N[np.ix_(new_idx, new_idx)]

        if GENsnx.Nc is not None: 
            GENsnx.Nc  = GENsnx.Nc[np.ix_(new_idx, new_idx)]

        if GENsnx.Q is not None: 
            GENsnx.Q  = GENsnx.Q[np.ix_(new_idx, new_idx)]

        if GENsnx.b is not None:
            GENsnx.b  = GENsnx.b[new_idx]

        if GENsnx.x0 is not None:
            GENsnx.x0  = GENsnx.x0[new_idx]

        if GENsnx.sig0 is not None:
            GENsnx.sig0  = GENsnx.sig0[new_idx]

        if GENsnx.x is not None:
            GENsnx.x  = GENsnx.x[new_idx]

        if GENsnx.sig is not None:
            GENsnx.sig  = GENsnx.sig[new_idx]

        # Set all index
        GENsnx.set_par_ind()


    # Set satellite positions
    #------------------------------------
    def set_spos(GENsnx):

        """
        Reorganize the different parameters to put satellite positions first

        Parameters
        ----------
        GENsnx : GENsinew instance

        """

        # Get orbital parameters index
        npar  = GENsnx.npar
        ispos = GENsnx.ispos 

        # Set new index
        diff1d    = np.setdiff1d(np.arange(npar), ispos)
        new_idx   = np.concatenate([ispos, diff1d])

        # Reorganize parameters and normal equation
        if GENsnx.param is not None:
            GENsnx.param = [GENsnx.param[i] for i in new_idx]

        if GENsnx.N is not None: 
            GENsnx.N  = GENsnx.N[np.ix_(new_idx, new_idx)]

        if GENsnx.Nc is not None: 
            GENsnx.Nc  = GENsnx.Nc[np.ix_(new_idx, new_idx)]

        if GENsnx.Q is not None: 
            GENsnx.Q  = GENsnx.Q[np.ix_(new_idx, new_idx)]

        if GENsnx.b is not None:
            GENsnx.b  = GENsnx.b[new_idx]

        if GENsnx.x0 is not None:
            GENsnx.x0  = GENsnx.x0[new_idx]

        if GENsnx.sig0 is not None:
            GENsnx.sig0  = GENsnx.sig0[new_idx]

        if GENsnx.x is not None:
            GENsnx.x  = GENsnx.x[new_idx]

        if GENsnx.sig is not None:
            GENsnx.sig  = GENsnx.sig[new_idx]

        # Set all index
        GENsnx.set_par_ind()


    # Compute H matrix
    #-------------------------------------
    def compute_H(GENsnx):
        """
        Compute H matrix

        Parameters
        ----------
        GENsnx : GENsinex instance

        """

        GENsnx.H = invspd(GENsnx.C.T@GENsnx.C)@GENsnx.C.T

    
    # Compute C matrix
    #-------------------------------------
    # def compute_C(GENsnx):
    #     """
    #     Compute C matrix ---to write---
        
    #     param self: GENsnx instance

    #     """

    #     pass
    

    # Compute orbite tabular positions
    #-------------------------------------
    def compute_orb(GENsnx):
        """
        Compute orbite tabular position using orbite parameters and C matrix
        
        Parameters
        ----------
        GENsnx: GENsnx instance
        """

        ##Check if C matrix is already computed
        if GENsnx.C is None:
            GENsnx.compute_C()

        ##Get estimated orbital parameters (removing x0 values)
        dp = GENsnx.x[GENsnx.iorbp] - GENsnx.x0[GENsnx.iorbp] ##On sélectionne les paramètres orbitaux
        dr = (GENsnx.C@dp).reshape(-1, 3) ##on veut bien X Y et Z sur les trois colonnes

        ##Positions r0 + delta r
        GENsnx.sat_pos = GENsnx.r0[:, :3] + dr


    # Transform NEQ from orbital parameters to positions
    #-------------------------------------------------------
    def Npp2Nrr(GENsnx):
        """
        Transform NEQ from orbital parameters to satellite positions 
        Step 1 combination method (Hugentobler et al.)
        
        Parameters
        ----------
        GENsnx: GENsnx instance

        Returns
        -------
        snx_Nrr : GENsinex instance

        """

        # Get order of different elements
        snx_Nrr = GENsnx.copy()
        snx_Nrr.set_par_ind()

        # Check if H matrix is computed
        if snx_Nrr.H is None:
            snx_Nrr.compute_H()

        # Order parameters to get orbital parameters first
        snx_Nrr.set_orbp()
        snx_Nrr.set_par_ind()

        # Transform NEQ
        nop  = len(snx_Nrr.iorbp) ##number of orbital parameters
        nnop = snx_Nrr.npar - nop ##total numb. of param - numb. orbital param = numb. of non orbital param
        In   = np.eye(nnop)

        snx_Nrr.N = block_diag(snx_Nrr.H.T, In)@snx_Nrr.N@block_diag(snx_Nrr.H, In) ##Npp to Nrr, parameters to positions
        snx_Nrr.b = block_diag(snx_Nrr.H.T, In)@snx_Nrr.b

        # Set prior vector : change prior of orbit parameters to prior satellite position
        snx_Nrr.x0 = np.concatenate([snx_Nrr.r0[:, :3].flatten(order='C'), snx_Nrr.x0[-nnop:]])

        # Set and order new parameters - create a parameter for each new satellite position
        npos = np.shape(snx_Nrr.C)[0] ## number of positions
        spos = []
        comp = ['X', 'Y', 'Z']

        for i, tpos in enumerate(snx_Nrr.C_tsnx): ##we create a position parameter object for each component position and for each date of the orbit
            r = record()
            r.type  = f'SP{snx_Nrr.sat}'
            r.code  = f'SP-{comp[i % 3]}'
            r.pt    = 'A '
            r.soln  = '----'
            r.tref  = tpos
            r.unit  = 'm   '
            r.const = '2'

            spos.append(r)

        # Order new parameters regarding the previous ones
        param = snx_Nrr.param[nop:] ##other parameters

        snx_Nrr.param = spos + param
        snx_Nrr.set_par_ind()

        # Update number of parameters 
        snx_Nrr.npar = npos + nnop

        return snx_Nrr
    

    # Transform NEQ from positions to orbital parameters
    #-------------------------------------------------------
    def Nrr2Npp(GENsnx, snxref):
        """
        Transform NEQ from satellite positions to orbital parameters 
        Step 3 combination method (Hugentobler et al.)
        
        Parameters
        ----------
        GENsnx: GENsnx instance

        Returns
        -------
        snx_Npp : GENsinex instance

        """

        # Get order of different elements
        snx_Npp = GENsnx.copy()
        snx_Npp.set_par_ind()

        # Get C matrix and prior orbit parameters from reference solution/sinex
        iref = snxref.iorbp
        if iref is not None and snxref.C is not None : 
            C       = snxref.C
            orbp_x0 = snxref.x0[iref] ##prior
            orbp_pa = [snxref.param[i] for i in iref] ##full parameter information


        else : 
            print('WARNING: choose a reference with orbital parameters')
            return None

        # Order parameters to get satellite positions first
        snx_Npp.set_spos()
        snx_Npp.set_par_ind()

        # Transform NEQ
        npos = len(snx_Npp.ispos) ##number of satellite position
        nnop = snx_Npp.npar - npos ##total numb. of param - numb. satellite pos. = numb. of non orbital param
        In   = np.eye(nnop)

        snx_Npp.N = block_diag(C.T, In)@snx_Npp.N@block_diag(C, In) ##Npp to Nrr, parameters to positions
        snx_Npp.b = block_diag(C.T, In)@snx_Npp.b

        # Set prior vector : change prior of orbit parameters to prior satellite position
        snx_Npp.x0 = np.concatenate([orbp_x0, snx_Npp.x0[-nnop:]])

        # Set and order new parameters - create a parameter for each new satellite position
        snx_Npp.param = orbp_pa + snx_Npp.param[-nnop:]

        # Set index of new parameters
        snx_Npp.set_par_ind()

        # Update number of parameters 
        snx_Npp.npar = np.shape(C)[1] + nnop

        # Update orbital elements : C and r0
        snx_Npp.C      = copy.deepcopy(snxref.C)
        snx_Npp.C_reft = copy.deepcopy(snxref.C_reft)
        snx_Npp.C_tdd  = copy.deepcopy(snxref.C_tdd)
        snx_Npp.C_tsnx = copy.deepcopy(snxref.C_tsnx)

        snx_Npp.r0      = copy.deepcopy(snxref.r0)
        snx_Npp.r0_reft = copy.deepcopy(snxref.r0_reft)
        snx_Npp.r0_tdd  = copy.deepcopy(snxref.r0_tdd)
        snx_Npp.r0_tsnx = copy.deepcopy(snxref.r0_tsnx)

        return snx_Npp


    # # Orbite transformation
    # #-------------------------------------
    # def orb_transfo(GENsnx, GENref):
    #     """
    #     Transform NEQ from on orbital parametrization (param GENsnx) to another (GENref)

    #     Returns
    #     -------
    #     Return a new sinex instance with parameters transformation at Normal Equation Level
        

    #     Parameters
    #     ----------
    #     GENsnx: GENsinex instance, orbital parameters to transform
    #     GENref: GENsinex instance, reference parametrization; be carefull to choose a good reference
    #     """

    #     ##Check if H matrix is already computed
    #     if GENsnx.H is None:
    #         GENsnx.compute_H()

    #     GENnew = GENsnx.copy() ##we create a new sinex instance for the modification

    #     #####STEP 1 : orbital parameters > satellite positions#####
    #     ##block In to keep non orbital parameters unchange
    #     nnop = np.shape(GENnew.N)[0] - np.shape(GENnew.orb_param)[0] ##total numb. of param - numb. orbital param = numb. of non orbital param
    #     In   = np.eye(nnop)

    #     GENnew.N = block_diag(GENnew.H.T, In)@GENnew.N@block_diag(GENnew.H, In) ##Npp to Nrr, parameters to positions
    #     GENnew.b = block_diag(GENnew.H.T, In)@GENnew.b

    #     #####STEP 2 : change a priori orbit position to the reference prior (GENref)#####
    #     dr0 = GENnew.r0[:, :3] - GENref.r0[:, :3] ##diff apriori
    #     dr0 = dr0.flatten(order='C')

    #     dx0 = np.zeros(np.shape(GENnew.N)[0])
    #     dx0[GENnew.iorbp[0]:GENnew.iorbp[0]+len(dr0)] = dr0
    #     GENnew.b += np.dot(GENnew.N, dx0) #GENnew.b + GENnew.N @(dx0.reshape(-1,1))

    #     #####STEP 3 : satellite positions > orbital parameters, using C matrix of reference sinew (GENref)#####
    #     GENnew.N = block_diag(GENref.C.T, In)@GENnew.N@block_diag(GENref.C, In) ##orbite positions to new orbital parameters
    #     GENnew.b = block_diag(GENref.C.T, In)@GENnew.b

    #     #####Final STEP : set index, orbital elements, change r0...####
    #     ##set a priori orbital positions
    #     GENnew.r0 = GENref.r0

    #     ##set new parameters names
    #     innop = np.setdiff1d(np.arange(len(GENnew.x0)), np.array(GENnew.iorbp)) ##index of non orbital parameters

    #     newp = [GENref.param[i] for i in GENref.iorbp] ##new orbital parameters
    #     oldp = [GENnew.param[i] for i in innop]        ##keep previous non orbital parameters
    #     GENnew.param = newp + oldp

    #     ##set new index
    #     GENnew.set_par_ind()

    #     ##change prior vector (change prior of new orbital elements)
    #     new_x0 = GENref.x0[GENref.iorbp]
    #     old_x0 = GENnew.x0[innop]
    #     GENnew.x0 = np.concatenate((new_x0, old_x0))

    #     ##change C matrix
    #     GENnew.C = GENref.C

    #     ##reset constrain matrix
    #     GENnew.Nc = np.zeros(np.shape(GENnew.N))

    #     ##number of parameters
    #     GENnew.npar = np.shape(GENnew.N)[0]
    #     GENnew.orb_param = GENref.orb_param ##new parametrization is given by the reference

    #     return GENnew

#####+ gérer les problèmes d'index + les npar     ##### ??    

    # Transform orbite parameters into orbit positions 
    # Pas sur que l'on puisse en faire une fonction générale
    #-------------------------------------
    # def p2r(GENsnx):
    #     """
    #     transform orbite parameters (p) into satellite positions (r), without going through NEQ, only using C matrix
        
    #     param self: GENsnx instance

    #     """
    #     GENsnx.pos_sat
    #     GENsnx.pos_sat = 


    # Transform orbit positions into orbit parameters
    #-------------------------------------
    # def r2p(GENsnx):
    #     """
    #     Compute C matrix
        
    #     param self: GENsnx instance
    #     param r   : array-like (vector), new a priori values

    #     """


    # Change a priori orbite satellite positions
    #-------------------------------------
    def chg_prior(GENsnx, r):
        """
        Compute C matrix
        
        param self: GENsnx instance
        param r   : array-like (vector), new a priori values

        """

        
        


    # Create sinex instance from SINEX file
    #--------------------------------------
    @classmethod
    def read(self, file, dont_read=[], gps_pco_freqs=2):
      
        """
        Create sinex instance from SINEX file

        Returns
        -------
        snx : sinex instance

        Parameters
        ----------
        file : str
            SINEX file to read
        dont_read : list
            List of keywords to indicate which blocks should not be read.
            dont_read can include the following keywords:
              - 'matrices' in order not to read matrices
              - 'comments' in order not to read all "comment" blocks
              - 'apriori'  in order not to read a priori information
              - 'metadata' in order not to read receivers, antennas...
              - 'stats' in order not to read SOLUTION/STATISTICS block
        gps_pco_freqs : int (2 or 3)
            Number of frequencies to be read in 'SITE/GPS_PHASE_CENTER' block
              - 2: two frequencies (default)
              - 3: three frequencies
        """
        
        # Initialization
        snx = sinex()
        snx.file = os.path.basename(file)

        # Open input SINEX file
        if (file[-3:] == '.gz'):
            f = gzip.open(file, 'rt', encoding='latin-1')
        elif (file[-2:] == '.Z'):
            f = StringIO(unlzw3.unlzw(Path(file)).decode())
        else:
            f = open(file, encoding='latin-1')

        with f:

            # Read 1st line
            line = f.readline()
            snx.version = line[6:10]
            snx.agency = line[11:14]
            snx.t = re.sub(' ', '0', line[15:27])
            snx.start = re.sub(' ', '0', line[32:44])
            snx.end = re.sub(' ', '0', line[45:57])
            snx.tech = line[58]
            snx.const = line[66]
            snx.content = line[68:].strip()

            # Read rest of the file to get list and addresses of blocks
            # Also get types of the matrices (COVA/CORR/INFO)
            blocks = []
            addresses = []
            while (line):
                if (line[0] == '+'):
                    blocks.append(line[1:line.find(' ')].strip())
                    addresses.append(f.tell())
                    if (blocks[-1] == 'SOLUTION/MATRIX_ESTIMATE'):
                        type_matest = line[28:32]
                    elif (blocks[-1] == 'SOLUTION/MATRIX_APRIORI'):
                        type_matapr = line[27:31]
                    elif (blocks[-1] == 'SOLUTION/ESTIMATES'):
                        blocks[-1] = 'SOLUTION/ESTIMATE'
                line = f.readline()

            # Read FILE/REFERENCE block -> snx.ref
            if ('FILE/REFERENCE' in blocks) and not('comments' in dont_read):
                snx.ref = record()
                f.seek(addresses[blocks.index('FILE/REFERENCE')])
                line = f.readline()
                while (line[0] != '-'):
                    if (line[0] != '*'):
                        setattr(snx.ref, line[1:19].strip().lower(), line[20:].strip())
                    line = f.readline()

            # Read FILE/COMMENT block -> snx.comment
            if ('FILE/COMMENT' in blocks) and not('comments' in dont_read):
                snx.comment = []
                f.seek(addresses[blocks.index('FILE/COMMENT')])
                line = f.readline()
                while (line[0] != '-'):
                    if (line[0] != '*'):
                        snx.comment.append(line[1:].rstrip())
                    line = f.readline()

            # Read INPUT/HISTORY block -> snx.input
            if ('INPUT/HISTORY' in blocks) and not('comments' in dont_read):
                snx.input = []
                f.seek(addresses[blocks.index('INPUT/HISTORY')])
                line = f.readline()
                while (line[0] != '-'):
                    if ((line[0] != '*') and (line[1:2] == '+')):
                        r = record()
                        r.version = line[6:10]
                        r.agency = line[11:14]
                        r.t = line[15:27]
                        r.start = line[32:44]
                        r.end = line[45:57]
                        r.tech = line[58:59]
                        r.npar = int(line[60:65])
                        r.const = line[66:67]
                        r.content = line[68:].strip()
                        snx.input.append(r)
                    line = f.readline()

            # Read INPUT/FILES block -> complement snx.input
            if ('INPUT/FILES' in blocks) and not('comments' in dont_read):
                f.seek(addresses[blocks.index('INPUT/FILES')])
                line = f.readline()
                while (line[0] != '-'):
                    if (line[0] != '*'):
                        agency = line[1:4]
                        t = line[5:17]
                        if (agency+t in [inp.agency+inp.t for inp in snx.input]):
                            i = [inp.agency+inp.t for inp in snx.input].index(agency+t)
                            snx.input[i].file = line[18:47]
                            snx.input[i].description = line[48:].strip()
                    line = f.readline()

            # Read INPUT/ACKNOWLEDGEMENTS block -> snx.acks
            if ('INPUT/ACKNOWLEDGEMENTS' in blocks) and not('comments' in dont_read):
                snx.acks = []
                f.seek(addresses[blocks.index('INPUT/ACKNOWLEDGEMENTS')])
                line = f.readline()
                while (line[0] != '-'):
                    if (line[0] != '*'):
                        r = record()
                        r.agency = line[1:4]
                        r.description = line[5:].strip()
                        snx.acks.append(r)
                    line = f.readline()

            # Read SOLUTION/STATISTICS block
            if ('SOLUTION/STATISTICS' in blocks) and not('stats' in dont_read):
                snx.stats = record()
                f.seek(addresses[blocks.index('SOLUTION/STATISTICS')])
                line = f.readline()
                while (line[0] != '-'):
                    if (line[0] != '*'):
                        if ('NUMBER OF OBSERVATIONS' in line[1:31]):
                            snx.stats.nobs = round(float(line[32:].replace('D', 'E')))
                        elif ('NUMBER OF UNKNOWNS' in line[1:31]):
                            snx.stats.nunk = round(float(line[32:].replace('D', 'E')))
                        elif ('SAMPLING INTERVAL' in line[1:31]):
                            snx.stats.sampling = float(line[32:].replace('D', 'E'))
                        elif ('SQUARE SUM OF RESIDUALS' in line[1:31]):
                            snx.stats.vPv = float(line[32:].replace('D', 'E'))
                        elif ('PHASE MEASUREMENTS SIGMA' in line[1:31]):
                            snx.stats.sigphase = float(line[32:].replace('D', 'E'))
                        elif ('CODE MEASUREMENTS SIGMA' in line[1:31]):
                            snx.stats.sigcode = float(line[32:].replace('D', 'E'))
                        elif ('NUMBER OF DEGREES OF FREEDOM' in line[1:31]):
                            snx.stats.dof = round(float(line[32:].replace('D', 'E')))
                        elif ('VARIANCE FACTOR' in line[1:31]):
                            snx.stats.vf = float(line[32:].replace('D', 'E'))
                        elif ('WEIGHTED SQUARE SUM OF O-C' in line[1:31]):
                            snx.stats.lPl = float(line[32:].replace('D', 'E'))
                        elif ('WRMS OF POSTFIT RESIDUALS' in line[1:31]):
                            snx.stats.wrms = float(line[32:].replace('D', 'E'))
                    line = f.readline()

            # Read SITE/ID block -> snx.sta
            if ('SITE/ID' in blocks):
                snx.sta = []
                f.seek(addresses[blocks.index('SITE/ID')])
                line = f.readline()
                while (line[0] != '-'):
                    if (line[0] != '*'):
                        r = record()
                        r.code = line[1:5].upper()
                        r.pt = line[6:8]
                        r.domes = line[9:18]
                        r.tech = line[19:20]
                        r.description = line[21:43]
                        r.lon = line[44:55]
                        r.lat = line[56:67]
                        if (r.lat[0:4] == '  0-'):
                            r.lat = ' -0 ' + r.lat[4:]
                        r.h = line[68:75]
                        r.rec = []
                        r.ant = []
                        r.ecc = []
                        r.soln = []
                        snx.sta.append(r)
                    line = f.readline()

            # Read SOURCE/ID block -> snx.rs
            if ('SOURCE/ID' in blocks):
                snx.rs = []
                f.seek(addresses[blocks.index('SOURCE/ID')])
                line = f.readline()
                while (line[0] != '-'):
                    if (line[0] != '*'):
                        r = record()
                        r.code = line[1:5]
                        r.iers = line[6:14]
                        r.icrf = line[15:31]
                        r.comments = line[32:].strip()
                        snx.rs.append(r)
                    line = f.readline()

            # Read SITE/RECEIVER block -> snx.sta[*].rec
            if ('SITE/RECEIVER' in blocks) and not('metadata' in dont_read):
                f.seek(addresses[blocks.index('SITE/RECEIVER')])
                line = f.readline()
                while (line[0] != '-'):
                    if (line[0] != '*'):
                        code = line[1:5].upper()
                        pt = line[6:8]

                        # PATCH: Add possibly missing station into snx.sta
                        if (not(code+pt in [s.code+s.pt for s in snx.sta])):
                            r = record()
                            r.code = code
                            r.pt = pt
                            r.domes = default_domes
                            r.tech = 'P'
                            r.description = 22*' '
                            r.lon = 11*' '
                            r.lat = 11*' '
                            r.h = 7*' '
                            r.rec = []
                            r.ant = []
                            r.ecc = []
                            r.soln = []
                            snx.sta.append(r)

                        i = [s.code+s.pt for s in snx.sta].index(code+pt)
                        r = record()
                        r.start = line[16:28]
                        r.end = line[29:41]
                        r.type = line[42:62]
                        r.serie = line[63:68]
                        r.firmware = '{0:<11s}'.format(line[69:].strip())
                        snx.sta[i].rec.append(r)
                    line = f.readline()

            # Read SITE/ANTENNA block -> snx.sta[*].ant
            if ('SITE/ANTENNA' in blocks) and not('metadata' in dont_read):
                f.seek(addresses[blocks.index('SITE/ANTENNA')])
                line = f.readline()
                while (line[0] != '-'):
                    if (line[0] != '*'):
                        code = line[1:5].upper()
                        pt = line[6:8]
                        i = [s.code+s.pt for s in snx.sta].index(code+pt)
                        r = record()
                        r.start = line[16:28]
                        r.end = line[29:41]
                        r.type = line[42:62]
                        r.serie = line[63:68]
                        if (len(line) > 72):
                            if (isfloat(line[69:])):
                                r.daz = '{0:4d}'.format(round(float(line[69:])))
                            else:
                                r.daz = '   0'
                        else:
                            r.daz = '   0'
                        snx.sta[i].ant.append(r)
                    line = f.readline()

            # Read SITE/ECCENTRICITY block -> snx.sta[*].ecc
            if ('SITE/ECCENTRICITY' in blocks) and not('metadata' in dont_read):
                f.seek(addresses[blocks.index('SITE/ECCENTRICITY')])
                line = f.readline()
                while (line[0] != '-'):
                    if (line[0] != '*'):
                        code = line[1:5].upper()
                        pt = line[6:8]
                        i = [s.code+s.pt for s in snx.sta].index(code+pt)
                        r = record()
                        r.start = line[16:28]
                        r.end = line[29:41]
                        r.system = line[42:45]
                        r.dx = [0]*3
                        r.dx[0] = line[46:54]
                        r.dx[1] = line[55:63]
                        r.dx[2] = line[64:72]
                        snx.sta[i].ecc.append(r)
                    line = f.readline()

            # Read SITE/GPS_PHASE_CENTER block -> snx.gpspco
            if ('SITE/GPS_PHASE_CENTER' in blocks) and not('metadata' in dont_read):
                snx.gpspco = []
                f.seek(addresses[blocks.index('SITE/GPS_PHASE_CENTER')])
                line = f.readline()
                while (line[0] != '-'):
                    if (line.strip()) and (line[0] != '*'):
                        r = record()
                        r.type = line[1:21]
                        r.serie = line[22:27]
                        r.dx = [[0]*3 for i in range(4)]
                        r.dx[0][0] = line[28:34]
                        r.dx[0][1] = line[35:41]
                        r.dx[0][2] = line[42:48]
                        r.dx[1][0] = line[49:55]
                        r.dx[1][1] = line[56:62]
                        r.dx[1][2] = line[63:69]
                        r.model = line[70:80]
                        line = f.readline()
                        r.dx[2][0] = line[28:34]
                        r.dx[2][1] = line[35:41]
                        r.dx[2][2] = line[42:48]
                        r.dx[3][0] = line[49:55]
                        r.dx[3][1] = line[56:62]
                        r.dx[3][2] = line[63:69]
                        snx.gpspco.append(r)
                    line = f.readline()
                        
            # Read SITE/GAL_PHASE_CENTER block -> snx.galpco
            if ('SITE/GAL_PHASE_CENTER' in blocks) and not('metadata' in dont_read):
                snx.galpco = []
                f.seek(addresses[blocks.index('SITE/GAL_PHASE_CENTER')])
                line = f.readline()
                while (line[0] != '-'):
                    if (line.strip()) and (line[0] != '*'):
                        r = record()
                        r.type = line[1:21]
                        r.serie = line[22:27]
                        r.dx = [[0]*3 for i in range(6)]
                        r.dx[0][0] = line[28:34]
                        r.dx[0][1] = line[35:41]
                        r.dx[0][2] = line[42:48]
                        r.dx[1][0] = line[49:55]
                        r.dx[1][1] = line[56:62]
                        r.dx[1][2] = line[63:69]
                        r.model = line[70:80]
                        line = f.readline()
                        r.dx[2][0] = line[28:34]
                        r.dx[2][1] = line[35:41]
                        r.dx[2][2] = line[42:48]
                        r.dx[3][0] = line[49:55]
                        r.dx[3][1] = line[56:62]
                        r.dx[3][2] = line[63:69]
                        line = f.readline()
                        r.dx[4][0] = line[28:34]
                        r.dx[4][1] = line[35:41]
                        r.dx[4][2] = line[42:48]
                        r.dx[5][0] = line[49:55]
                        r.dx[5][1] = line[56:62]
                        r.dx[5][2] = line[63:69]                        
                        snx.galpco.append(r)
                    line = f.readline()
                    
            # Read SOLUTION/EPOCHS block -> snx.sta[*].soln
            if ('SOLUTION/EPOCHS' in blocks):
                f.seek(addresses[blocks.index('SOLUTION/EPOCHS')])
                line = f.readline()
                while (line[0] != '-'):
                    if (line[0] != '*'):
                        code = line[1:5].upper()
                        pt = line[6:8]
                        if (code+pt in [s.code+s.pt for s in snx.sta]):
                            i = [s.code+s.pt for s in snx.sta].index(code+pt)
                            r = record()
                            r.soln = line[9:13]
                            r.datastart = re.sub(' ', '0', line[16:28])
                            r.dataend = re.sub(' ', '0', line[29:41])
                            r.datamean = re.sub(' ', '0', line[42:54])
                            snx.sta[i].soln.append(r)
                    line = f.readline()

            # PATCH: Add soln field for possibly missing stations in SOLUTION/EPOCHS block
            if (snx.sta):
                for s in snx.sta:
                    if (len(s.soln) == 0):
                        r = record()
                        r.soln = '----'
                        r.datastart = '00:000:00000'
                        r.dataend = '00:000:00000'
                        r.datamean = '00:000:00000'
                        s.soln.append(r)

            # Read SOLUTION/ESTIMATE block -> snx.param, snx.x and snx.sig
            if ('SOLUTION/ESTIMATE' in blocks):
                snx.param = []
                snx.x = []
                snx.sig = []
                f.seek(addresses[blocks.index('SOLUTION/ESTIMATE')])
                line = f.readline()
                i = -1
                while (line[0] != '-'):
                    if (line[0] != '*'):
                        i += 1
                        r = record()
                        r.type = line[7:13]
                        r.code = line[14:18].upper()
                        r.pt = line[19:21]
                        r.soln = line[22:26]
                        r.tref = re.sub(' ', '0', line[27:39])
                        r.unit = line[40:44]
                        r.const = line[45:46]
                        snx.param.append(r)
                        snx.x.append(float(line[47:68].replace('D', 'E')))
                        snx.sig.append(float(line[69:80].replace('D', 'E')))
                    line = f.readline()
                snx.x = np.array(snx.x)
                snx.sig = np.array(snx.sig)
                snx.npar = len(snx.param)
            else:
                snx.npar = 0

            # Read SOLUTION/APRIORI block -> snx.prior, snx.x0 and snx.sig0
            if ('SOLUTION/APRIORI' in blocks) and not('apriori' in dont_read):
                snx.prior = []
                snx.x0 = []
                snx.sig0 = []
                f.seek(addresses[blocks.index('SOLUTION/APRIORI')])
                line = f.readline()
                while (line[0] != '-'):
                    if (line[0] != '*'):
                        r = record()
                        r.type = line[7:13]
                        r.code = line[14:18].upper()
                        r.pt = line[19:21]
                        r.soln = line[22:26]
                        r.tref = re.sub(' ', '0', line[27:39])
                        r.unit = line[40:44]
                        r.const = line[45:46]
                        snx.prior.append(r)
                        snx.x0.append(float(line[47:68].replace('D', 'E')))
                        snx.sig0.append(float(line[69:80].replace('D', 'E')))
                    line = f.readline()
                snx.x0 = np.array(snx.x0)
                snx.sig0 = np.array(snx.sig0)
                if (snx.npar is None):
                    snx.npar = len(snx.prior)
            else:
                snx.prior = None

            # PATCH: Change "UT1" a priori parameters to "UT"
            if (snx.param):
                for p in snx.param:
                    if (p.type == 'UT1   '):
                        p.type = 'UT    '

            if (snx.prior):
                for p in snx.prior:
                    if (p.type == 'UT1   '):
                        p.type = 'UT    '

            # Read SOLUTION/MATRIX_ESTIMATE block -> snx.Q
            if ('SOLUTION/MATRIX_ESTIMATE' in blocks) and not('matrices' in dont_read):
                Q = np.zeros((snx.npar, snx.npar))
                f.seek(addresses[blocks.index('SOLUTION/MATRIX_ESTIMATE')])
                line = f.readline()
                while (line[0] != '-'):
                    if (line[0] != '*'):
                        i = int(line[1:6]) - 1
                        j = int(line[7:12]) - 1
                        if (line[13:34].strip()):
                            Q[i,j] = float(line[13:34].replace('D', 'E'))
                            Q[j,i] = Q[i,j]
                        if (line[35:56].strip()):
                            Q[i,j+1] = float(line[35:56].replace('D', 'E'))
                            Q[j+1,i] = Q[i,j+1]
                        if (line[57:78].strip()):
                            Q[i,j+2] = float(line[57:78].replace('D', 'E'))
                            Q[j+2,i] = Q[i,j+2]
                    line = f.readline()

                # Case of a covariance matrix
                if (type_matest == 'COVA'):
                    snx.Q = Q

                # Case of a correlation matrix
                elif (type_matest == 'CORR'):
                    d = np.diag(Q).copy()
                    Q[range(snx.npar), range(snx.npar)] = 1
                    snx.Q = d*(Q*d).T

                # Case of a normal matrix
                elif (type_matest == 'INFO'):
                    snx.Q = invspd(Q)

            # Read SOLUTION/MATRIX_APRIORI block -> snx.Nc
            if ('SOLUTION/MATRIX_APRIORI' in blocks) and not('apriori' in dont_read) and not('matrices' in dont_read):
                Q = np.zeros((snx.npar, snx.npar))
                f.seek(addresses[blocks.index('SOLUTION/MATRIX_APRIORI')])
                line = f.readline()
                while (line[0] != '-'):
                    if (line[0] != '*'):
                        i = int(line[1:6]) - 1
                        j = int(line[7:12]) - 1
                        Q[i,j] = float(line[13:34].replace('D', 'E'))
                        Q[j,i] = Q[i,j]
                        if (line[35:56].strip()):
                            Q[i,j+1] = float(line[35:56].replace('D', 'E'))
                            Q[j+1,i] = Q[i,j+1]
                        if (line[57:78].strip()):
                            Q[i,j+2] = float(line[57:78].replace('D', 'E'))
                            Q[j+2,i] = Q[i,j+2]
                    line = f.readline()

                # Case of a covariance matrix
                if (type_matapr == 'COVA'):

                    # PATCH: if there are parameters with zero a priori variances,
                    if (np.any(np.diag(Q) == 0)):
                        indc = np.nonzero(np.diag(Q))[0]
                        snx.Nc = np.zeros((snx.npar, snx.npar))
                        snx.Nc[np.ix_(indc,indc)] = invspd(Q[np.ix_(indc,indc)])

                    # Else,
                    else:
                        snx.Nc = invspd(Q)

                # Case of a correlation matrix
                elif (type_matapr == 'CORR'):
                    d = np.diag(Q).copy()
                    Q[range(snx.npar), range(snx.npar)] = 1
                    snx.Nc = invspd(d*(Q*d).T)

                # Case of a normal matrix
                elif (type_matapr == 'INFO'):
                    snx.Nc = Q

            # Read SOLUTION/NORMAL_EQUATION_VECTOR block -> snx.b
            if ('SOLUTION/NORMAL_EQUATION_VECTOR' in blocks) and not('matrices' in dont_read):
                snx.b = np.zeros(snx.npar)
                f.seek(addresses[blocks.index('SOLUTION/NORMAL_EQUATION_VECTOR')])
                line = f.readline()
                i = -1
                while (line[0] != '-'):
                    if (line[0] != '*'):
                        try:
                            i = i+1
                            snx.b[i] = float(line[47:68].replace('D', 'E'))
                        except:
                            i = int(line[1:6]) - 1
                            snx.b[i] = float(line[7:28].replace('D', 'E'))
                    line = f.readline()

            # Read SOLUTION/DECOMPOSED_NORMAL_VECTOR block -> snx.b
            if ('SOLUTION/DECOMPOSED_NORMAL_VECTOR' in blocks) and not('matrices' in dont_read):
                snx.b = np.zeros(snx.npar)
                f.seek(addresses[blocks.index('SOLUTION/DECOMPOSED_NORMAL_VECTOR')])
                line = f.readline()
                i = -1
                while (line[0] != '-'):
                    if (line[0] != '*'):
                        i = int(line[1:6]) - 1
                        snx.b[i] = float(line[7:28].replace('D', 'E'))
                    line = f.readline()

            # Read SOLUTION/NORMAL_EQUATION_MATRIX (or SOLUTION/DECOMPOSED_NORMAL_MATRIX) block -> snx.N
            if (('SOLUTION/NORMAL_EQUATION_MATRIX' in blocks) or ('SOLUTION/DECOMPOSED_NORMAL_MATRIX' in blocks)) and not('matrices' in dont_read):
                snx.N = np.zeros((snx.npar, snx.npar))
                if ('SOLUTION/NORMAL_EQUATION_MATRIX' in blocks):
                    f.seek(addresses[blocks.index('SOLUTION/NORMAL_EQUATION_MATRIX')])
                else:
                    f.seek(addresses[blocks.index('SOLUTION/DECOMPOSED_NORMAL_MATRIX')])
                line = f.readline()
                while (line[0] != '-'):
                    if (line[0] != '*'):
                        i = int(line[1:6]) - 1
                        j = int(line[7:12]) - 1
                        snx.N[i,j] = float(line[13:34].replace('D', 'E'))
                        snx.N[j,i] = snx.N[i,j]
                        if (line[35:56].strip()):
                            snx.N[i,j+1] = float(line[35:56].replace('D', 'E'))
                            snx.N[j+1,i] = snx.N[i,j+1]
                        if (line[57:78].strip()):
                            snx.N[i,j+2] = float(line[57:78].replace('D', 'E'))
                            snx.N[j+2,i] = snx.N[i,j+2]
                    line = f.readline()
                        
        # In case of a normal equation without solution, copy snx.prior into snx.param
        if (snx.prior) and (snx.param is None):
            snx.param = copy.deepcopy(snx.prior)
            snx.x = np.zeros(snx.npar)
            snx.sig = np.zeros(snx.npar)
        
        # If SINEX file contains any parameter,
        if (snx.param is not None):

            # Clean prior information
            snx.clean_prior()

            # Sort parameters
            snx.sort_params()

            # Set parameter indices
            snx.set_par_ind()
            
            # Clean station list
            snx.clean_sta()
            
            # Clean radiosource list and attribute IERS names to radiource coordinate parameters
            snx.clean_rs()
            
            # Convert radiosource coordinates into mas if needed
            if (len(snx.irs) > 0):
                if ('rad' in snx.param[snx.irs[0]].unit):
                    irs = snx.irs + [i+1 for i in snx.irs]
                    f = np.ones(snx.npar)
                    f[irs] = 1/mas2rad
                    snx.x *= f
                    snx.sig *= f
                    if (snx.Q is not None):
                        snx.Q = (snx.Q*f).T*f
                    if (snx.x0 is not None):
                        snx.x0 *= f
                        snx.sig0 *= f
                    if (snx.N is not None):
                        snx.N = (snx.N/f).T/f
                        snx.b /= f
                    if (snx.Nc is not None):
                        snx.Nc = (snx.Nc/f).T/f
                    for i in irs:
                        snx.param[i].unit = 'mas '

        return snx

    # Load sinex instance from pickle file
    #-------------------------------------
    @classmethod
    def load(self, file, load_mat=True):
        
        """
        Load sinex instance from pickle file

        Returns
        -------
        snx : sinex instance

        Parameters
        ----------
        file : str
            pickle file to read
        load_mat : bool, optional
            Whether to load matrices. Default is True.
        
        """
        
        # Load everything but matrices
        snx = pickle.load(open(file, 'rb'))
        
        # Load matrices if possible and requested
        if (os.path.isfile(file+'.mat')) and (load_mat):
            mat = pickle.load(open(file+'.mat', 'rb'))
            snx.Q = mat.Q
            snx.N = mat.N
            snx.b = mat.b
            snx.Nc = mat.Nc
        
        return snx
    
    
    # Set indices of parameter categories
    #------------------------------------
    # def set_par_ind(snx):

    #     """
    #     Set indices of parameter categories
        
    #     """
        
    #     if (snx.npar > 0):
        
    #         # Array of parameter types
    #         types = np.array([p.type for p in snx.param])
    #         types1 = np.array([p.type[1:4] for p in snx.param])
    #         types2 = np.array([p.type[0:5] for p in snx.param])
            
    #         # Station positions
    #         snx.ix = np.nonzero(types == 'STAX  ')[0].tolist()

    #         # Station velocities
    #         snx.iv = np.nonzero(types == 'VELX  ')[0].tolist()
            
    #         # PSD parameters
    #         snx.ipsd = np.nonzero(np.isin(types1, ['EXP', 'LOG']))[0].tolist()
            
    #         # Seasonal terms
    #         snx.iseas = np.nonzero(np.isin(types2, ['A1COS', 'A1SIN', 'A2COS', 'A2SIN']))[0].tolist()
            
    #         # Radiosource coordinates
    #         snx.irs = np.nonzero(types == 'RS_RA ')[0].tolist()

    #         # X-pole coordinates
    #         snx.ixpo = np.nonzero(types == 'XPO   ')[0].tolist()

    #         # X-pole rates
    #         snx.ixpor = np.nonzero(types == 'XPOR  ')[0].tolist()

    #         # Y-pole coordinates
    #         snx.iypo = np.nonzero(types == 'YPO   ')[0].tolist()

    #         # Y-pole rates
    #         snx.iypor = np.nonzero(types == 'YPOR  ')[0].tolist()
            
    #         # UT1-UTC offsets
    #         snx.iut = np.nonzero(types == 'UT    ')[0].tolist()

    #         # LODs
    #         snx.ilod = np.nonzero(types == 'LOD   ')[0].tolist()
            
    #         # X-nutations
    #         snx.inutx = np.nonzero(types == 'NUT_X ')[0].tolist()

    #         # Y-nutations
    #         snx.inuty = np.nonzero(types == 'NUT_Y ')[0].tolist()

    #         # Geocenter coordinates
    #         snx.igc = np.nonzero(types == 'XGC   ')[0].tolist()
            
    #         # Scale factors
    #         snx.isc = np.nonzero(types == 'DSC   ')[0].tolist()

    #         # Satellite x-PCOs
    #         snx.isatax = np.nonzero(types == 'SATA_X')[0].tolist()

    #         # Satellite y-PCOs
    #         snx.isatay = np.nonzero(types == 'SATA_Y')[0].tolist()

    #         # Satellite z-PCOs
    #         snx.isataz = np.nonzero(types == 'SATA_Z')[0].tolist()
            
    #         # Transformation parameters
    #         snx.iR = np.nonzero(np.isin(types, ['RX    ', 'RY    ', 'RZ    ']))[0].tolist()
    #         snx.iS = np.nonzero(types == 'SC    ')[0].tolist()
    #         snx.iT = np.nonzero(np.isin(types, ['TX    ', 'TY    ', 'TZ    ']))[0].tolist()
    #         snx.iA = np.nonzero(np.isin(types, ['AX    ', 'AY    ', 'AZ    ']))[0].tolist()
    #         snx.itrans = snx.iT+snx.iS+snx.iR+snx.iA

    #         # Transformation parameter rates
    #         snx.idR = np.nonzero(np.isin(types, ['dRX   ', 'dRY   ', 'dRZ   ']))[0].tolist()
    #         snx.idS = np.nonzero(types == 'dSC   ')[0].tolist()
    #         snx.idT = np.nonzero(np.isin(types, ['dTX   ', 'dTY   ', 'dTZ   ']))[0].tolist()
    #         snx.idtrans = snx.idT+snx.idS+snx.idR

    #     else:
            
    #         snx.ix = []
    #         snx.iv = []
    #         snx.ipsd = []
    #         snx.iseas = []
    #         snx.irs = []
    #         snx.ixpo = []
    #         snx.ixpor = []
    #         snx.iypo = []
    #         snx.iypor = []
    #         snx.iut = []
    #         snx.ilod = []
    #         snx.inutx = []
    #         snx.inuty = []
    #         snx.igc = []
    #         snx.isc = []
    #         snx.isatax = []
    #         snx.isatay = []
    #         snx.isataz = []
    #         snx.iR = []
    #         snx.iS = []
    #         snx.iT = []
    #         snx.iA = []
    #         snx.itrans = []
    #         snx.idR = []
    #         snx.idS = []
    #         snx.idT = []
    #         snx.idtrans = []