import numpy as np
import ot
import wasserstein1D as wa
import quadrature as qd
from time import time
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns



point_clouds = np.load("/Users/vladimir/Desktop/work/sliced-wasserstein/sliced_wasserstein/code_to_release/data/3D_pointcloud.npy")

X_points = point_clouds[2]
Y_points = point_clouds[34]

#X_points = point_clouds[3]
#Y_points = point_clouds[35]

X_weights = np.ones(X_points.shape[0])
X_weights /= np.sum(X_weights) #weights associated to the points in X, by default uniform weights

Y_weights = np.ones(Y_points.shape[0])
Y_weights /= np.sum(Y_weights) #weights associated to the points in Y, by default uniform weights

d = 3 #dimension

integrande = lambda t: wa.projected_wasserstein_1D_general(X_points,Y_points,X_weights,Y_weights,t,p = 2) #integrand function


#Generate the different benchmark for each method

N_iter = 100 #number of independant runs to benchmark each methods

n_projections_complete = [i for i in range(7,15,4)]
n_projections = (np.array((n_projections_complete ))+1)**2 #Number of projections direction

iid_value, iid_times = np.zeros((len(n_projections),N_iter)),np.zeros((len(n_projections),N_iter))
unifortho_value, unifortho_times = np.zeros((len(n_projections),N_iter)), np.zeros((len(n_projections),N_iter))
if d == 3:
    qmc_3d_value, qmc_3d_times = np.zeros((len(n_projections),N_iter)),np.zeros((len(n_projections),N_iter))
    spherical_value, spherical_times = np.zeros((len(n_projections),N_iter)),np.zeros((len(n_projections),N_iter))
    incomplete_harmonic_3d_value, harmonic_incomplete_3d_times = np.zeros((len(n_projections),N_iter)),np.zeros((len(n_projections),N_iter))
isvmf_value, isvmf_times = np.zeros((len(n_projections),N_iter)), np.zeros((len(n_projections),N_iter))
ope_value, ope_times = np.zeros((len(n_projections),N_iter)), np.zeros((len(n_projections),N_iter))
shcv_value, shcv_times = np.zeros((len(n_projections),N_iter)), np.zeros((len(n_projections),N_iter))
harmonic_incomplete_value, harmonic_incomplete_times  = np.zeros((len(n_projections),N_iter)), np.zeros((len(n_projections),N_iter))
CV_up_value, CV_up_times = np.zeros((len(n_projections),N_iter)),np.zeros((len(n_projections),N_iter))
CV_low_value, CV_low_times = np.zeros((len(n_projections),N_iter)), np.zeros((len(n_projections),N_iter))
rep_value, rep_times = np.zeros((len(n_projections),N_iter)), np.zeros((len(n_projections),N_iter))
repshcv_value, rep_shcv_times = np.zeros((len(n_projections),N_iter)), np.zeros((len(n_projections),N_iter))
sphericalshcv_value, sphericalshcv_times = np.zeros((len(n_projections),N_iter)), np.zeros((len(n_projections),N_iter))



#for the complete harmonic ensemble only when d=3 (the number of points scales as L^{d-1})

harmonic_complete_value, harmonic_complete_times = np.zeros((len(n_projections_complete),N_iter)),np.zeros((len(n_projections_complete),N_iter))
N_exp = 100

i = 0
for n in n_projections:
    print('n=',n)
    res_mc = np.zeros(N_exp)
    res_cv = np.zeros(N_exp)
    res_lo = np.zeros(N_exp)
    res_up = np.zeros(N_exp)
    res_unif_ortho = np.zeros(N_exp)
    res_harmonic_incomplete = np.zeros(N_exp)
    res_isvmf = np.zeros(N_exp)
    res_ope = np.zeros(N_exp)
    res_unif_ortho = np.zeros(N_exp)
    res_rep = np.zeros(N_exp)
    res_repshcv = np.zeros(N_exp)
    res_sphericalshcv = np.zeros(N_exp)


    times_mc = np.zeros(N_exp)
    times_cv = np.zeros(N_exp)
    times_lo = np.zeros(N_exp)
    times_up = np.zeros(N_exp)
    times_unif_ortho = np.zeros(N_exp)
    times_harmonic_incomplete = np.zeros(N_exp)
    times_isvmf = np.zeros(N_exp)
    times_ope = np.zeros(N_exp)
    times_unif_ortho = np.zeros(N_exp)
    times_rep = np.zeros(N_exp)
    times_repshcv = np.zeros(N_exp)
    times_sphericalshcv = np.zeros(N_exp)

    for s in range(N_exp):
        np.random.seed(s)

        t0 = time()
        I_mc = qd.QuadratureIid(n,d).integrate(integrande)
        t_end = time()-t0
        times_mc[s] = t_end
        res_mc[s] = I_mc

        t0 = time()
        I_cv = qd.SHCV(n,3, 5).integrate(integrande)
        t_end = time()-t0
        times_cv[s] = t_end
        res_cv[s] = I_cv
        
        t0 = time()
        I_unif_ortho = qd.QuadratureUnifOrtho(n,d).integrate(integrande)
        t_end = time()-t0
        times_unif_ortho[s] = t_end
        res_unif_ortho[s] = I_unif_ortho
        
        t0 = time()
        I_cv_lo = qd.CVlow(n).CV_low(X_points,Y_points,X_weights,Y_weights,2)
        t_end = time()-t0
        times_lo[s] = t_end
        res_lo[s] = I_cv_lo
        
        t0 = time()
        I_cv_up = qd.CVup(n).CV_up(X_points,Y_points,X_weights,Y_weights,2)
        t_end = time()-t0
        times_up[s] = t_end
        res_up[s] = I_cv_up


        if 0.1 * n > 2 : 
            t0 = time()
            I_isvmf = qd.QuadratureISvmf(n, r = 0.3, dim = 3).integrate(integrande)
            t_end = time()-t0
            times_isvmf[s] = t_end
            res_isvmf[s] = I_isvmf 
        
        #Very slow, uncomment at your own risk
        """t0 = time()
        I_harmonic_incomplete = qd.QuadratureIncompleteHarmonicEnsemble(n,3).integrate(integrande,nb_trial_max = 1000)
        t_end = time()-t0
        times_harmonic_incomplete[s] = t_end
        res_harmonic_incomplete[s] = (I_harmonic_incomplete-SW)**2"""

        t0 = time()
        I_ope = qd.QuadratureOPE(int(n),d-1).integrate(integrande)
        t_end = time()-t0
        times_ope[s] = t_end
        res_ope[s] = I_ope

        t0 = time()
        I_rep = qd.QuadratureRepelledIid(n,d, epsilon = 1/n, seed = s).integrate(integrande)
        t_end = time()-t0
        times_rep[s] = t_end
        res_rep[s] = I_rep

        t0 = time()
        I_repshcv = qd.QuadratureSHCVRepelled(n,d, epsilon = 1/n, seed = s, max_degree = 5).integrate(integrande)
        t_end = time()-t0
        times_repshcv[s] = t_end
        res_repshcv[s] = I_repshcv


        t0 = time()
        I_sphericalshcv = qd.QuadratureSphericalSHCV(n,5).integrate(integrande)
        t_end = time()-t0
        times_sphericalshcv[s] = t_end
        res_sphericalshcv[s] = I_sphericalshcv
        
                
    iid_value[i] = res_mc
    shcv_value[i] = res_cv
    CV_low_value[i] = res_lo
    CV_up_value[i] = res_up
    isvmf_value[i] = res_isvmf
    unifortho_value[i] = res_unif_ortho
    harmonic_incomplete_value[i] = res_harmonic_incomplete
    ope_value[i] = res_ope
    rep_value[i] = res_rep
    repshcv_value[i] = res_repshcv
    sphericalshcv_value[i] = res_sphericalshcv
    
    iid_times[i] = times_mc
    shcv_times[i] = times_cv
    CV_up_times[i] = times_up
    CV_low_times[i] = times_lo
    isvmf_times[i] = times_isvmf
    unifortho_times[i] = times_unif_ortho
    harmonic_incomplete_times[i] = times_harmonic_incomplete
    ope_times[i] = times_ope
    rep_times[i] = times_rep
    rep_shcv_times[i] = times_repshcv
    sphericalshcv_times[i] = times_sphericalshcv

    i += 1

 
i = 0
for n in n_projections_complete:
  
    print('n=',n)
    res_harmonic_complete = np.zeros(N_exp)
    times_harmonic_complete = np.zeros(N_exp)

    for s in range(N_exp):
        np.random.seed(s)
        t0 = time()
        I_harmonic_complete = qd.QuadratureHarmonic(n,d).integrate(integrande)
        t_end = time()-t0
        times_harmonic_complete[s] = t_end
        res_harmonic_complete[s] = I_harmonic_complete
    
    harmonic_complete_value[i] = res_harmonic_complete
    harmonic_complete_times[i] = times_harmonic_complete
    i += 1


if d == 3 :
    i = 0
    for n in n_projections:
        print('n=',n)
        res_qmc = np.zeros(N_exp)
        res_spherical = np.zeros(N_exp)
        res_harmonic_3d = np.zeros(N_exp)

        times_qmc = np.zeros(N_exp)
        times_spherical = np.zeros(N_exp)
        times_harmonic_3d = np.zeros(N_exp)

        for s in range(N_exp):
            
            np.random.seed(s)
            t0 = time()
            I_qmc = qd.QMCQuadrature3D(n).integrate(integrande)
            t_end = time()-t0
            times_qmc[s] = t_end
            res_qmc[s] = I_qmc

            t0 = time()
            I_spherical = qd.QuadratureSphericalEnsemble(n).integrate(integrande)
            t_end = time()-t0
            times_spherical[s] = t_end
            res_spherical[s] = I_spherical

            #Once again pretty slow
            """t0 = time()
            I_harmonic_3d = qd.QuadratureIncompleteHarmonicEnsemble3d(n).integrate(integrande,nb_trial_max = 1000)
            t_end = time()-t0
            times_harmonic_3d[s] = t_end
            res_harmonic_3d[s] = (I_harmonic_3d-SW)**2"""

        
                
        qmc_3d_value[i] = res_qmc
        incomplete_harmonic_3d_value[i] = res_harmonic_3d
        spherical_value[i] = res_spherical
    
        qmc_3d_times[i] = times_qmc
        harmonic_incomplete_3d_times[i] = times_harmonic_3d
        spherical_times[i] = times_spherical

        i += 1



#np.save("n_projections_pc_234.npy", n_projections)
#np.save("n_projections_complete_pc_234.npy", n_projections_complete)

#np.save("iid_value_pc_234.npy",iid_value)
#np.save("iid_times_pc_234.npy",iid_times)


#np.save("unifortho_value_pc_234.npy",unifortho_value)
#np.save("unifortho_times_pc_234.npy",unifortho_times)


#np.save("isvmf_value_pc_234.npy",isvmf_value)
#np.save("isvmf_times_pc_234.npy",isvmf_times)


#np.save("shcv_value_pc_234.npy",shcv_value)
#np.save("shcv_times_pc_234.npy",shcv_times)



#np.save("cvup_value_pc_234.npy",CV_up_value)
#np.save("cvup_times_pc_234.npy",CV_up_times)


#np.save("cvlow_value_pc_234.npy",CV_low_value)
#np.save("cvlow_times_pc_234.npy",CV_low_times)



#np.save("harmonic_complete_value_pc_234.npy",harmonic_complete_value)
#np.save("harmonic_complete_times_pc.npy",harmonic_complete_times)


#np.save("ope_value_pc_234.npy",ope_value)
#np.save("ope_times_pc_234.npy",ope_times)

#np.save("ope_value_pc_234.npy",ope_value)
#np.save("ope_times_pc_234.npy",ope_times)

#np.save("rep_values_pc_234.npy", rep_value)
#np.save("rep_times_pc_234.npy", rep_times)


#if d == 3 : 

    #np.save("qmc_value_pc_234.npy",qmc_3d_value)
    #np.save("qmc_times_pc_234.npy",qmc_3d_times)

    #np.save("spherical_value_pc_234.npy",spherical_value)
    #np.save("spherical_times_pc_234.npy",spherical_times)



#np.save("repshcv_values_pc_234.npy", repshcv_value)
#np.save("repshcv_times_pc_234.npy", times_repshcv)


#np.save("sphericalshcv_values_pc_234.npy", sphericalshcv_value)
#np.save("sphericalshcv_times_pc_234.npy", sphericalshcv_times)

#Generate the boxplots

np.random.seed(1)
SW = qd.QMCQuadrature3D(10000).integrate(integrande) #True value of the integrand
iid_dev = (iid_value - SW)
unifortho_dev = (unifortho_value - SW)
ope_dev = (ope_value - SW)
shcv_dev = (shcv_value - SW)
cvup_dev = (CV_up_value - SW)
cvlow_dev = (CV_low_value - SW)
isvmf_dev = (isvmf_value - SW)
harmonic_complete_dev = (harmonic_complete_value - SW)
spherical_dev = (spherical_value - SW)
qmc_dev = (qmc_3d_value - SW)
repshcv_dev = (repshcv_value-SW)
repiid_dev = (rep_value - SW)
shcv_spherical_dev = (sphericalshcv_value-SW)
n = n_projections_complete


mpl.rcParams['mathtext.fontset'] = 'stix'
mpl.rcParams['font.family'] = 'STIXGeneral'

sns.set(style="ticks")

plt.figure(figsize=(14, 8))
plt.ticklabel_format(style='sci', axis='x', scilimits=(0,0))
mpl.rcParams['xtick.labelsize'] = 22
mpl.rcParams['ytick.labelsize'] = 22
plt.rc('axes', labelsize=22)
plt.rc('legend', fontsize=22)
mpl.rcParams['ps.useafm'] = True
mpl.rcParams['pdf.use14corefonts'] = True
mpl.rcParams['text.usetex'] = True 
mpl.rc('text', usetex = True)


data = [iid_dev , isvmf_dev, unifortho_dev, cvup_dev, cvlow_dev,shcv_dev, repshcv_dev, repiid_dev, ope_dev, harmonic_complete_dev, spherical_dev, shcv_spherical_dev ,  qmc_dev]  # List of datasets
labels = [
    r'$\mathrm{i.i.d.}$', r'$\mathrm{ISVMF}$', r'$\mathrm{Unifortho}$',
    r'$\mathrm{CV\ up}$', r'$\mathrm{CV\ low}$', r'$\mathrm{SHCV.}$',
    r'$\mathrm{Repelled\ SHCV.}$', r'$\mathrm{Repelled}$',
    r'$\mathrm{OPE.}$', r'$\mathrm{Harmonic}$', r'$\mathrm{Spherical}$',
    r'$\mathrm{Spherical\ SHCV}$', r'$\mathrm{QMC}$'
]
colors = ['blue', 'steelblue', 'lightblue', 'green', 'limegreen', 'lightgreen', 'olive', 'red', 'darkred', 'firebrick', 'tomato', 'mistyrose', 'magenta'] 



positions = []
group_width = 3  
offset = group_width / len(data)  

for i, x in enumerate(n):
    positions.extend([x - group_width/2 + offset*(j+0.5) for j in range(len(data))])

flattened_data = [dataset[i] for i in range(len(n)) for dataset in data]

print("Flattened data lengths:", [len(dataset) for dataset in data])
print("Total boxplot positions:", len(positions))

boxplots = plt.boxplot(flattened_data, positions=positions, widths=offset*0.8, patch_artist=True)

for patch, color in zip(boxplots['boxes'], colors * len(n)):
    patch.set_facecolor(color)

plt.xticks(n, labels=[r'$n=%d$' % ((x+1)**2) for x in n])
plt.xlabel(r'$\mathrm{Number \, of \, projections}$')
plt.ylabel(r'$\mathrm{Value}$')
plt.legend(handles=[plt.Line2D([0], [0], color=color, lw=4) for color in colors],
           labels=labels, loc='upper right', prop={'size': 10})

ax = plt.gca()
ax.set_ylim([-0.005, 0.005])

#plt.savefig("boxplots3d_335.pdf")

plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()

