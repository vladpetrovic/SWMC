import numpy as np
import scipy
#from sliced_wasserstein 
import wasserstein1D as wa
import dppy
from dppy.multivariate_jacobi_ope import MultivariateJacobiOPE
from spherical_harmonics import SphericalHarmonics
from spherical_harmonics.utils import l2norm


#I Toolbox of functions

def sample_spherical(N,ndim) : 
    '''
    Sample N iid points on the ndim-sphere

    N: int number of points to sample
    d: int number of dimensions
    '''
    vec = np.random.randn(ndim, N)
    vec /= np.linalg.norm(vec, axis=0)
    return vec.T

def sample_UnifOrtho(N,ndim):
    ''' 
    Sample N points according to the UnifOrtho law

    N: int number of points to project onto
    d: int number of dimensions
    '''
    k = N//ndim
    sample = scipy.stats.ortho_group.rvs(dim=ndim,size = k)
    return np.reshape(sample,(k*ndim,ndim))

def schur(A_inv,B,C,D):
    '''
    Calclulate the Schur complement of the block matrix (A_inv, B // C, D)

    A_inv: kxk array
    B: kx1 array 
    C: 1xk array
    D: 1x1 array
    '''
    return D - C.transpose()@A_inv@B

def inv(A_inv,B,C,D):
    '''
    Compute the inverse of the block matrix (A_inv, B // C, D) via the Schur complement method

    A_inv: kxk array
    B: kx1 array 
    C: 1xk array
    D: 1x1 array
    '''
    n = A_inv.shape[0]
    M_inv = np.zeros((n+1,n+1))
    BC = np.outer(B,C)
    M_inv[:n,:n] = A_inv + (1/schur(A_inv,B,C,D))*A_inv@BC@A_inv
    M_inv[:n,n] = -(1/schur(A_inv,B,C,D))*A_inv@B
    M_inv[n,:n] = - 1/(schur(A_inv,B,C,D))*C.transpose()@A_inv
    M_inv[n,n] = 1/schur(A_inv,B,C,D)
    return M_inv


def stereographic_inverse_complex_to_sphere(x):
    '''
    Compute the inverse stereographic map from the complex plane to the 2d sphere

    x: complex
    '''
    return [(2*x.real)/(abs(x)**2+1), (2*x.imag)/(abs(x)**2+1), (abs(x)**2-1)/(abs(x)**2+1)]

def quadrature(weights, nodes, fun):
    '''
    integrate the function fun

    weights: array, contains the weights of the quadrature
    nodes: array, contains the nodes on which the quadrature is evaluated
    fun: function, function to integrate
    '''
    eval_func = fun(nodes)
    return np.dot(weights, eval_func)

def spher_to_cart(x) :
    '''
    Turns the spherical coordinates into their cartesian counterpart 

    x: array, elements in spherical coordinates to turn into cartesian coordinates
    '''
    y = np.atleast_2d(x).copy()
    n, d = y.shape[0], y.shape[1]
    cart = np.ones((n,d+1))
    cart[:,0] = np.cos(y[:,0])
    for i in range(1,d):
        cart[:,i] = np.prod(np.sin(y[:,:i]), axis=1)*np.cos(y[:,i])
        cart[:,-1] = np.prod(np.sin(y[:,:]), axis=1)
    return cart

def cart2sph3d(x):
    '''
    Turns the cartesian coordinates into their spherical counterpart in 3D

    x: array, elements in cartesian coordinates to turn into spherical coordinates
    '''
    elev = np.arccos(x[2])
    az = np.arctan2(x[1],x[0])                           
    return elev, az

def spherical_harmonic_3D(k,l,x):
  '''
  Evaluate the complex spherical harmonic Y_k^l in the specific case of 3D

  k,l: int, -l + 1 <= k <= l parameters of the spherical harmonic
  x: array, elements on which the spherical harmonic is evaluated
  '''
  [phi,theta] = cart2sph3d(x)
  return scipy.special.sph_harm(k, l, theta, phi, out=None)

def real_spherical_harmonics3d(k,l,x):
  '''
  Turns the complex Y_k^l harmonic into the real one in 3d

  k,l: int, -l <= k <= l parameters of the spherical harmonic
  x: array, elements on which the spherical harmonic is evaluated
  '''
  if k < 0:
    return np.sqrt(2)*((-1)**k)*np.imag(spherical_harmonic_3D(abs(k),l,x))
  if k == 0:
    return np.real(spherical_harmonic_3D(0,l,x))
  if k > 0:
    return np.sqrt(2)*((-1)**k)*np.real(spherical_harmonic_3D(abs(k),l,x))

def features3d(n,x):
  '''
  Computes the array of features in 3d
  
  n: int, number of spherical harmonics to consider
  x: array, elements on which the features are evaluated
  '''
  harmonics = np.empty((n,x.shape[1]))
  ind = 0
  for l in range(int(np.sqrt(n))):
    for k in range(-l,l+1):
      harmonics[ind] = real_spherical_harmonics3d(k,l,x)
      ind += 1
  for k in range(n-(int(np.sqrt(n)))**2):
    harmonics[ind] = real_spherical_harmonics3d(k - (int(np.sqrt(n))),int(np.sqrt(n)),x)
    ind += 1
  return harmonics.T/harmonics[0,0]

def Phi2d(sample,L):
  '''
  Computes the array of features in 2d
  
  sample: array, elements on which the features are evaluated
  L: int, number of spherical harmonics to consider
  '''
  N = sample.shape[0]
  args = np.arctan2(sample[:,1],sample[:,0])
  H = np.zeros((N,L+1))
  H[:,0] = (np.ones(N))/np.sqrt(2*np.pi)
  for j in range(1,L+1):
    if (j % 2): 
        w = (j//2)+1
        H[:,j] = np.cos(w*args)/np.sqrt(np.pi)
    else:
        w = j//2
        H[:,j] = np.sin(w*args)/np.sqrt(np.pi)
  return H

def generate_spiral_points(N):
    '''
    Generate the (deterministic) spiral points on the 2-sphere
    
    N: int, number of points
    '''
    z = np.array([(1-(2*i-1)/N) for i in range (1,N+1)])
    phi_1 = np.arccos(z)
    phi_2 = 1.8 * np.sqrt(N) * phi_1 
    return np.array([np.sin(phi_1)*np.cos(phi_2), np.sin(phi_1)*np.sin(phi_2), np.cos(phi_1)])

#II Methods suited for any dimension

class QuadratureIid :
    '''
    Compute the standard iid Monte Carlo quadrature on the d-sphere with

    N: int number of points to project onto
    d: int number of dimensions
    '''
    
    def __init__(self, N, ndim) :
        self.N, self.ndim = N, ndim
    
    def set_nodes_and_weights(self):
        '''
        Compute the nodes and weights for the corresponding quadrature method
        '''
        nodes = sample_spherical(self.N,self.ndim)
        weights = (1/self.N * np.ones([1,self.N])).flatten()
        return nodes.T , weights
    
    def integrate(self,fun):
      '''
      Evaluate the quadrature on the points sampled with the corresponding weights
      
      fun: function to integrate
      '''
      nodes, weights = self.set_nodes_and_weights()
      return quadrature(weights, nodes, fun)
    
class QuadratureUnifOrtho:
    '''
    Compute the Unifortho Monte Carlo quadrature on the d-sphere with

    N: int number of points to project onto
    d: int number of dimensions

    '''

    def __init__(self, N, ndim) :
        self.N , self.ndim = N, ndim
        self.k = N//ndim

    def check_parameters(self):
        '''
        Check if the method can be applied
        '''
        if self.k == 0 :
             raise ValueError('Number of points N={} < {}'.format(self.N,self.ndim))
    
    def set_nodes_and_weights(self):
        '''
        Compute the nodes and weights for the corresponding quadrature method
        '''
        nodes = sample_UnifOrtho(self.N,self.ndim)
        weights = (1/nodes.shape[0] * np.ones([nodes.shape[0]]))
        return nodes , weights
    
    def integrate(self,fun):
      '''
      Evaluate the quadrature on the points sampled with the corresponding weights
      
      fun: function to integrate
      '''
      nodes, weights = self.set_nodes_and_weights()
      return quadrature(weights, nodes.T, fun)

class HarmonicEnsembleComplete :
    '''
    Sample from the complete Harmonic Ensemble

    N: int maximal degree for spherical harmonics
    ndim: int number of dimensions

    '''

    def __init__(self, N, ndim):
        self.N,  self.ndim = N, ndim
        self.pi_N = int(((2*self.N+self.ndim-1)/(self.ndim-1))*scipy.special.binom(self.N+self.ndim-2,self.N))
    
    def Kernel(self,x,y):
        '''
        compute K_N(x,y)

        x: array, point on which the kernel has to be evaluated
        y: array, point on which the kernel has to be evaluated
        '''
        x,y = np.atleast_2d(x),np.atleast_2d(y)
        z = np.sum(x*y, axis=1)
        return (self.pi_N*scipy.special.eval_jacobi(self.N, (self.ndim-1)/2, (self.ndim-1)/2 - 1, z))/scipy.special.binom(self.N+(self.ndim-1)/2,self.N)
    

    def sample(self,nb_trial_max = 10000):
        '''
        sample from the harmonic ensemble

        nb_trial_max: int, number of rejections allowed, by default = 10000
        '''
        sample = np.zeros((self.pi_N, self.ndim))
        x_0 = (sample_spherical(1,self.ndim).T).flatten()
        sample[0] = x_0
        K_inv = np.zeros((self.pi_N,self.pi_N))
        K_inv[0][0] = 1/self.pi_N
        for n in range(1,self.pi_N):
            for trial in range(nb_trial_max):
                sample[n] = (sample_spherical(1,self.ndim).T).flatten()
                K_n_black = self.Kernel(sample[n],sample[:n])
                schur = self.pi_N -  K_n_black@K_inv[:n,:n]@K_n_black
                u = np.random.random()
                if u < schur/self.pi_N:
                    break    
            else:
                print('conditional x_{} | x_1,...,x_{}, rejection fails after {} proposals'.format(n + 1, n, trial))
            K_inv[:n+1,:n+1] = inv(K_inv[:n,:n],K_n_black ,K_n_black,self.pi_N)
        return sample
    
    

class QuadratureHarmonic(HarmonicEnsembleComplete):
    
    '''
    Compute the complete harmonic ensemble Monte Carlo quadrature on the d-sphere with

    N: int number of points to project onto
    d: int number of dimensions
    '''

    def __init__(self, N, ndim) :
        super().__init__(N,ndim)
    
    def set_nodes_and_weights(self):
        '''
        Compute the nodes and weights for the complete harmonic quadrature
        '''
        nodes = super().sample()
        weights = (1/self.pi_N * np.ones([1,self.pi_N])).flatten()
        return nodes , weights
    
    def integrate(self,fun):
      '''
      Evaluate the quadrature on the points sampled with the corresponding weights
      
      fun: function to integrate
      '''
      nodes, weights = self.set_nodes_and_weights()
      return quadrature(weights, nodes.T, fun)
    

class QuadratureOPE :
    '''
    Sample an OPE and compute the corresponding quadrature via a spherical change of coordinates

     N: int number of points to project onto
     ndim: number of dimensions
    '''

    def __init__(self, N, ndim):
        self.N = N
        self.dim = ndim
        self.sphere_area = (2*np.sqrt(np.pi)**(self.dim+1))/(scipy.special.gamma((self.dim+1)/2))
    
    def recalibrating(self, x):
        '''
        Affine transformation from [-1,1]^d to [0,2\pi]^d
        
        x: array, points to translate
        '''
        y = np.atleast_2d(x).copy()
        y[:,:y.shape[1]-1] = (np.pi/2)*(y[:,:y.shape[1]-1]+1)
        y[:,y.shape[1]-1] = np.pi*(y[:,y.shape[1]-1] + 1 )
        return y
    
     
    def jacobian_vec(self,x):
      '''
      Compute the jacobian of the spherical change of variables
      
      x: array, point on which the Jacobian has to be evaluated
      '''
      x = np.atleast_2d(x)
      n, d = x.shape
      y = self.recalibrating(x)
      exponents = np.arange(d - 1, -1, -1)
      sin_powers = np.power(np.sin(y[:, :-1]), exponents[None, :-1])
      product = np.prod(sin_powers, axis=1, keepdims=True)
      jacobian = ((np.pi ** d) * product) / (2 ** (d - 1))
      return jacobian
    
    def set_nodes_and_weights(self):
        '''
        Compute the nodes and weights for the complete harmonic quadrature
        '''
        jac_params = np.zeros((self.dim,2)) 
        dpp = MultivariateJacobiOPE(self.N, jac_params)
        sample = dpp.sample()
        nodes = spher_to_cart(self.recalibrating(sample))
        weights = self.jacobian_vec(sample).T/dpp.K(sample, eval_pointwise=True)
        return nodes, weights

    
    def integrate(self,fun) :
          '''
          Evaluate the quadrature on the points sampled with the corresponding weights
      
          fun: function to integrate
          '''
          nodes, weights = self.set_nodes_and_weights()
          return (quadrature(weights, nodes.T, fun)/self.sphere_area).item()
    
class SHCV:
    
    '''
    The SHCV method

     N: int, number of points to project onto
     ndim: int, number of dimensions
     max_degree: int, maximal spherical harmonics degree used
    '''

    def __init__(self, N, dim, max_degree):
        self.N = N
        self.dim, self.max_degree = dim, max_degree

    def set_nodes_and_weights(self):
        '''
        Compute the nodes and weights for the SHCV quadrature
        '''
        sample = sample_spherical(self.N,self.dim)
        if self.dim == 2:
           Phi = Phi2d(sample, self.max_degree)
           H = Phi[:,1:]
        else:
          Phi = SphericalHarmonics(self.dim, self.max_degree)
          H = Phi(sample)[:, 1:]
        pi = H @ np.linalg.inv(H.T @ H)@ H.T
        ones = np.ones((self.N,1))
        I = np.eye(self.N)
        num = ones.T @ (I - pi)
        den = ones.T @ (I- pi) @ ones
        return sample, num/den
    
    def integrate(self,fun) :
        '''
        Evaluate the quadrature on the points sampled with the corresponding weights
      
        fun: function to integrate
        '''
        nodes, weights = self.set_nodes_and_weights()
        return quadrature(weights, nodes.T, fun)
    
class PreComputeHarmonics:

  '''
  Compute and store the spherical harmonics to sample more efficiently the incomplete harmonic ensemble
  
  N: int, number of spherical harmonics to evaluate
  d: int, dimension
  '''

  def __init__(self, N, d):
    self.N = N
    self.d = d

  def compute_max_degree(self):
    '''
    For a given N, computes the number of spherical harmonics to evaluate
    '''
    i = 1
    while self.N > SphericalHarmonics(self.d, i).__len__():
      i += 1
    return i

  def Phi(self):
    '''
    Evaluate those harmonics up to the level computed
    '''
    max_degree = self.compute_max_degree()
    Phi = SphericalHarmonics(self.d, max_degree)
    return Phi

class HarmonicEnsemble(PreComputeHarmonics):

  '''
  Sample from the incomplete harmonic ensemble
  
  N: int, number of points to sample
  d: int, dimension
  '''

  def __init__(self, N, d):
    super().__init__(N,d)
    self.max_degree = super().compute_max_degree()
    self.Phi = super().Phi()
    self.pi_n = super().Phi().__len__()

  def features(self,x):
    '''
    Compute the feature of points on the sphere
    
    x: array, points on which the features should be evaluated
    '''
    x  = np.atleast_2d(x)
    return self.Phi(x)[:,:self.N]

  def kernel(self,x,y):
    '''
    Return the kernel K(x,y)
    
    x: array, points on which the features should be evaluated
    y: array, points on which the features should be evaluated
    '''
    return self.features(x)@self.features(y).T

  def sample_proposal(self,nb_trial_max = 10000) :
    '''
    Sample the first point of the incomplete harmonic ensemble
    
    nb_trial_max: int, maximal number of rejections, by default = 10000
    '''
    for trial in range(nb_trial_max):
      x = sample_spherical(1,self.d)
      K_xx = self.features(x)@self.features(x).T
      u = np.random.random()
      if u < K_xx/self.pi_n:
        break
    return x.T


  def harmonic_ensemble(self,nb_trials_max = 10000):
    '''
    Sample the incomplete harmonic ensemble
    
    nb_trial_max: int, maximal number of rejections, by default = 10000
    '''
    sample = np.zeros((self.N, self.d))
    phi = np.zeros((self.N, self.N))
    for n in range(self.N):
      for trial in range(nb_trials_max):
        sample[n] = self.sample_proposal(nb_trials_max).ravel()
        phi[n] = self.features(np.atleast_2d(sample[n]))
        K_xx = phi[n].dot(phi[n])  
        phi[n] -= phi[:n].dot(phi[n]).dot(phi[:n])
        schur = phi[n].dot(phi[n])
        if np.random.random() < schur / K_xx:
          phi[n] /= np.sqrt(schur)
          break
      else:
        print('conditional x_{} | x_1,...,x_{}, rejection fails after {} proposals'.format(n + 1, n, trial))
    return sample

class QuadratureIncompleteHarmonicEnsemble(HarmonicEnsemble):
  '''
  Perform the quadrature with samples from the incomplete harmonic ensemble

  N: int, number of points to project onto
  d: int, dimension
  '''

  def __init__(self, N, d):
      super().__init__(N,d)


  def set_nodes_and_weights(self,nb_trial_max):
      '''
      Compute the nodes and weights for the incomplete harmonic ensemble quadrature
      '''
      nodes = self.harmonic_ensemble(nb_trial_max)
      K_xx = np.einsum('ij,ji->i', self.features(nodes),self.features(nodes).T)
      weights = 1/K_xx
      return nodes, weights


  def integrate(self, fun, nb_trial_max) :
      '''
      Evaluate the quadrature on the points sampled with the corresponding weights
      
      fun: function to integrate
      '''
      nodes, weights = self.set_nodes_and_weights(nb_trial_max)
      return weights @ fun(nodes.T)
  

class CVup:
   '''
   Compute the CVup quadrature methode, specifically tailored for the sliced Wasserstein, returns SW_p^p
   
   N: int number of points to project onto
   '''
   
   def __init__(self,N):
      self.N = N

   def CV_up(self,mu,nu,mu_weights,nu_weights,p):
    '''
    Compute the CVup quadrature
    
    mu: array, support of the empirical measure mu
    nu: array, support of the empirical measure nu
    mu_weights: array, weights of the empirical measure mu
    mu_weights: array, weights of the empirical measure nu
    p: real, order of the sliced Wasserstein (SW_p)
    '''
    mu, nu = np.atleast_2d(mu), np.atleast_2d(nu)
    ndim = mu.shape[1]
    thetas = sample_spherical(self.N,ndim).T
    ws = wa.projected_wasserstein_1D_general(mu, nu, mu_weights, nu_weights, thetas, p)
    SW = np.mean(ws)
    mean_mu, mean_nu = np.average(mu, axis=0, weights= mu_weights), np.average(nu, axis=0, weights = nu_weights)
    cs = (thetas.T@mean_mu - thetas.T@mean_nu)**2  + np.average((mu.dot(thetas)- thetas.T@mean_mu)**2, axis = 0, weights = mu_weights) + np.average((nu.dot(thetas)- thetas.T@mean_nu)**2, axis = 0, weights = nu_weights)
    b = (np.linalg.norm(mean_mu - mean_nu)**2)/ndim + (np.average(np.linalg.norm(mu-mean_mu, axis=1)**2, axis = 0, weights = mu_weights) + np.average(np.linalg.norm(nu-mean_nu, axis=1)**2, axis = 0, weights = nu_weights))/ndim
    gamma = np.sum((ws-SW)*(cs-b))/np.sum((cs-b)**2)
    return SW - gamma*(np.mean(cs-b))

class CVlow:
  '''
   Compute the CVlow quadrature methode, specifically tailored for the sliced Wasserstein, returns SW_p^p
   
   N: int number of points to project onto
  '''
  
  def __init__(self,N):
    self.N = N
  
  def CV_low(self,mu,nu,mu_weights,nu_weights,p):
    '''
    Compute the CVlow quadrature
    
    mu: array, support of the empirical measure mu
    nu: array, support of the empirical measure nu
    mu_weights: array, weights of the empirical measure mu
    mu_weights: array, weights of the empirical measure nu
    p: real, order of the sliced Wasserstein (SW_p)
    '''
    mu, nu = np.atleast_2d(mu), np.atleast_2d(nu)
    ndim = mu.shape[1]
    thetas = sample_spherical(self.N,ndim).T
    ws = wa.projected_wasserstein_1D_general(mu, nu, mu_weights, nu_weights, thetas, p)
    SW = np.mean(ws)
    mean_mu, mean_nu = np.average(mu, axis=0, weights= mu_weights), np.average(nu, axis=0, weights = nu_weights)
    cs = (thetas.T@mean_mu - thetas.T@mean_nu)**2
    b = (np.linalg.norm(mean_mu - mean_nu)**2)/ndim
    gamma = np.sum((ws-SW)*(cs-b))/np.sum((cs-b)**2)
    return SW - gamma*(np.mean(cs-b))
  

class QuadratureISvmf :
  '''
  Computes an importance sampling quadrature by fitting a vmf distribution to the integrand
  
  N: int, number of nodes in the quadrature
  dim: int, dimension 
  r: real, number between 0 and 1, expressing the part of the budget to allocate to fit the vmf distribution
  '''

  def __init__(self, N, r, dim):
    self.N , self.r, self.dim = N, r, dim
    self.sphere_area = (2*np.sqrt(np.pi)**self.dim)/(scipy.special.gamma(self.dim/2))

  def fit_moment_vmf_to_integrand(self,fun):
    '''
    Compute the parameters of the best fitted vmf distribution
    
    fun: function, function to fit
    '''
    sample = sample_spherical(int(self.r*self.N), self.dim)
    data = fun(sample.T)
    i = np.argmax(data)
    info = lambda x: x.dot(x[i])
    relevance = np.where(info(sample) > 0)
    sample_bis = sample[relevance]
    data_bis = data[relevance]
    mean_hat = np.mean(data_bis*(sample_bis.T), axis=1)/(np.mean(data_bis))
    mean = mean_hat/np.linalg.norm(mean_hat)
    r_barre = np.linalg.norm(mean_hat)
    kappa = (r_barre*(self.dim - r_barre**2))/(1-r_barre**2)
    #The following two lines can be uncommented to get a better estimated of kappa
    #kappa -= (A(dim, kappa)-r_barre)/(1- A(dim,kappa)**2 -((d-1)/kappa)*A(dim,kappa))
    #kappa -= (A(dim, kappa)-r_barre)/(1- A(dim,kappa)**2 -((d-1)/kappa)*A(dim,kappa))
    return sample, data, kappa, mean

  def integrate(self,fun):
      '''
      Evaluate the quadrature on the points sampled with the corresponding weights
      
      fun: function to integrate
      '''
      all = self.fit_moment_vmf_to_integrand(fun)
      mean = all[3]
      vmf_plus = scipy.stats.vonmises_fisher(mean/np.linalg.norm(mean) , all[2] )
      vmf_minus = scipy.stats.vonmises_fisher(-mean/np.linalg.norm(mean) , all[2] )
      sample = np.empty((int((1-self.r)*self.N),self.dim))
      binom = scipy.stats.binom(int((1-self.r)*self.N),0.5)
      tx = binom.rvs(1).item()
      sample[:tx] = vmf_plus.rvs(tx)
      sample[tx:] = vmf_minus.rvs(int((1-self.r)*self.N)-tx)
      data = fun(sample.T)
      return self.r*np.mean(all[1]) + (1-self.r)*(np.mean((2/(vmf_plus.pdf(sample)+vmf_minus.pdf(sample))* data ))/self.sphere_area)

class QuadratureRepelled: 
   '''
   Perform the quadrature with samples from the Poisson repelled process, mostly for theoretical uses

   rho: real, intensity of the Poisson process divided by the sphere area
   dim: int, dimension
   epsilon: real, repulsion parameter
   seed: int, seed
   '''
   
   def __init__(self, rho, dim, epsilon, seed):
      self.rho, self.dim, self.epsilon, self.seed = rho, dim, epsilon, seed

   def sample_poisson_pp(self):
      '''
      Sample from the Poisson point process on the sphere with intesity rho times the sphere area
      '''
      np.random.seed(self.seed)
      N = np.random.poisson(self.rho) # RB, minor: we shouldn't call it rho, or we should multiply by the area of the sphere
      return sample_spherical(N, self.dim)
   
  
   def repelled_ppp_euclidean_vectorized(self):
    '''
    Repulsion operator applied to the process sampled
    '''
    ppp = self.sample_poisson_pp()
    pairwise_squared_norms = 2 - 2*(ppp @ ppp.T)
    differences = ppp[:, np.newaxis, :] - ppp[np.newaxis, :, :] 
    scaled_differences = differences / pairwise_squared_norms[:, :, np.newaxis]**(self.dim/2.0)
    scaled_differences = np.nan_to_num(scaled_differences) 
    ppp_epsilon = ppp + self.epsilon * np.add.reduce(scaled_differences, axis=1)
    ppp_epsilon /= np.linalg.norm(ppp_epsilon, axis=1)[:,np.newaxis]
    return ppp_epsilon
   
   def set_nodes_and_weights(self):
      '''
      Compute the nodes and weights for the repelled Poisson quadrature
      '''
      nodes = self.repelled_ppp_euclidean_vectorized()
      weights = (1/self.rho * np.ones([1,self.rho])).flatten()
      return nodes.T , weights

   def integrate(self, fun):
    '''
    Evaluate the quadrature on the points sampled with the corresponding weights
      
    fun: function to integrate
    '''
    pppr = self.repelled_ppp_euclidean_vectorized()
    return (1/self.rho)*np.sum(fun(pppr.T))
   

  
class QuadratureRepelledIid: 
   
   '''
    Perform the quadrature with samples from the binomial repelled process

    N: int, number of points on which the quadrature is evaluated
    dim: int, dimension
    epsilon: real, repulsion parameter
    seed: int, seed
   '''
   
   def __init__(self, N, dim, epsilon, seed):
      self.N, self.dim, self.epsilon, self.seed = N, dim, epsilon, seed
   
   def repelled_iid(self):
    '''
    Sample from the repelled binomial process
    '''
    points = sample_spherical(self.N,self.dim)
    pairwise_squared_norms = 2 - 2*(points @ points.T)
    differences = points[:, np.newaxis, :] - points[np.newaxis, :, :]
    scaled_differences = differences / pairwise_squared_norms[:, :, np.newaxis]**(self.dim/2.0)
    scaled_differences = np.nan_to_num(scaled_differences) 
    points_epsilon = points + self.epsilon * np.add.reduce(scaled_differences, axis=1)
    points_epsilon /= np.linalg.norm(points_epsilon, axis=1)[:,np.newaxis] 
    return points_epsilon
   
   def set_nodes_and_weights(self):
      '''
      Compute the nodes and weights for the repelled binomial quadrature
      '''
      nodes = self.repelled_iid()
      weights = (1/self.N * np.ones([1,self.N])).flatten()
      return nodes.T , weights

   def integrate(self, fun):
     '''
     Evaluate the quadrature on the points sampled with the corresponding weights
      
     fun: function to integrate
     '''
     pppr = self.repelled_iid()
     return (1/self.N)*np.sum(fun(pppr.T))

   

class QuadratureSHCVRepelled(QuadratureRepelledIid):
      '''
      Perform the quadrature by first sampling the binomial repelled point process and then using the weights from SHCV

      N: int, number of points on which the quadrature is evaluated
      dim: int, dimension
      epsilon: real, repulsion parameter
      max_degree: int, maximal spherical harmonics degree used
      seed: int, seed
      '''
   
      def __init__(self, N, dim, epsilon, seed, max_degree) :
        super().__init__(N, dim, epsilon, seed)
        self.max_degree = max_degree

      def set_nodes_and_weights(self):
        '''
        Compute the nodes and weights for the repelled SHCV quadrature
        '''
        sample = self.repelled_iid()
        if self.dim == 2:
           Phi = Phi2d(sample, self.max_degree)
           H = Phi[:,1:]
        else:
          Phi = SphericalHarmonics(self.dim, self.max_degree)
          H = Phi(sample)[:, 1:]
        pi = H @ np.linalg.inv(H.T @ H)@ H.T
        ones = np.ones((self.N,1))
        I = np.eye(self.N)
        num = ones.T @ (I - pi)
        den = ones.T @ (I- pi) @ ones
        return sample, num/den
      
      def integrate(self,fun) :
        '''
        Evaluate the quadrature on the points sampled with the corresponding weights
      
        fun: function to integrate
        '''
        nodes, weights = self.set_nodes_and_weights()
        return quadrature(weights, nodes.T, fun)
      
#III Methods that only work on the 2-sphere (S^2)

class QuadratureSphericalEnsemble :
    '''
    Compute the spherical ensemble Monte Carlo quadrature on the 2-sphere with

    N: int number of points to project onto
    '''

    def __init__(self,N):
        self.N = N
    
    def sample_spherical_2d(self):
        '''
        Sample from the spherical ensemble in the complex plane
        '''
        Real_A = np.random.normal(loc=0.0, scale=1.0, size=(self.N, self.N))
        Im_A = np.random.normal(loc=0.0, scale=1.0, size=(self.N, self.N))
        A = Real_A + 1j * Im_A
        Real_B = np.random.normal(loc=0.0, scale=1.0, size=(self.N, self.N))
        Im_B = np.random.normal(loc=0.0, scale=1.0, size=(self.N, self.N))
        B = Real_B + 1j * Im_B
        C = np.linalg.inv(A)@B
        D = np.linalg.eigvals(C)
        return D
    
    def sample_spherical_3d(self):
        '''
        Sample from the spherical ensemble on the sphere
        '''
        H = self.sample_spherical_2d()
        return np.array([stereographic_inverse_complex_to_sphere(x) for x in H])
    
    def set_nodes_and_weights(self):
        '''
        Compute the nodes and weights for the spherical ensemble quadrature
        '''
        nodes = self.sample_spherical_3d()
        weights = (1/self.N * np.ones([1,self.N])).flatten()
        return nodes , weights
    
    def integrate(self,fun):
        '''
        Evaluate the quadrature on the points sampled with the corresponding weights
      
        fun: function to integrate
        '''
        nodes, weights = self.set_nodes_and_weights()
        return quadrature(weights, nodes.T, fun)
    

class QuadratureSphericalSHCV(QuadratureSphericalEnsemble):
    '''
    Compute the quadrature on the 2-sphere by first sampling from the spherical ensemble, and then applying the SHCV method

    N: int number of points to project onto
    max_degree: int, maximal spherical harmonics degree used
    '''
   
    def __init__(self, N, max_degree) :
      super().__init__(N)
      self.max_degree, self.dim = max_degree, 3

    
    def spherical_SHCV(self):
        '''
        Computes the nodes and weight of the spherical SHCV quadrature
        '''
        Phi = SphericalHarmonics(self.dim, self.max_degree)
        sample = self.set_nodes_and_weights()[0]
        N = sample.shape[0]
        H = Phi(sample)[:, 1:]
        pi = H @ np.linalg.inv(H.T @ H)@ H.T
        ones = np.ones((N,1))
        I = np.eye(N)
        num = ones.T @ (I - pi)
        den = ones.T @ (I- pi) @ ones
        return sample, num/den
      
    def integrate(self,fun) :
        '''
        Evaluate the quadrature on the points sampled with the corresponding weights
      
        fun: function to integrate
        '''
        nodes, weights = self.spherical_SHCV()
        return quadrature(weights, nodes.T, fun)
    

class QMCQuadrature3D :
    '''
    Compute the randomized spiral points Monte Carlo quadrature on the 2-sphere with

    N: int number of points to project onto
    '''

    def __init__(self,N):
        self.N, self.spiral_points = N, generate_spiral_points(N)
    
    def randomized_spiral_points(self) :
        '''
        Randomize the spiral points by applying a single random rotation to all of the points
        '''
        random_matrix = scipy.stats.ortho_group.rvs(3)
        return np.dot(random_matrix,self.spiral_points).T
    
    def set_nodes_and_weights(self):
        '''compute the nodes and weights for the corresponding quadrature method'''
        nodes = self.randomized_spiral_points()
        weights = (1/self.N * np.ones([1,self.N])).flatten()
        return nodes , weights
    
    def integrate(self,fun):
        '''
        Evaluate the quadrature on the points sampled with the corresponding weights
      
        fun: function to integrate
        '''
        nodes, weights = self.set_nodes_and_weights()
        return quadrature(weights, nodes.T, fun)
    

class HarmonicEnsemble3d():
    '''
    Sample from the harmonic ensemble in 3D (S^2) by using the implementation of the spherical harmonics in scipy
    
    N: int, number of points to sample
    '''

    def __init__(self, N):
      self.N = N
      self.pi_n = (int(np.sqrt(N)))**2

    def Phi(self,x):
      '''
      Compute the feature of points on the sphere
    
      x: array, points on which the features should be evaluated
      '''
      return features3d(self.N,x.T)

    def kernel(self,x,y):
      '''
      Compute the kernel matrix between two arrays x and y
      
      x: array
      y: array
      '''
      return self.features(x)@self.features(y).T

    def sample_proposal(self,nb_trial_max) :
      '''
        Sample the first point of the incomplete harmonic ensemble
    
        nb_trial_max: int, maximal number of rejections, by default = 10000
      '''
      for trial in range(nb_trial_max):
        x = sample_spherical(1,3).T
        K_xx =features3d(self.N,x)@features3d(self.N,x).T
        u = np.random.random()
        if u < K_xx/self.pi_n:
          break
      return x.T


    def harmonic_ensemble(self,nb_trials_max):
      '''
      Sample the incomplete harmonic ensemble
    
      nb_trial_max: int, maximal number of rejections, by default = 10000
      '''
      sample = np.zeros((self.N, 3))
      phi = np.zeros((self.N, self.N))
      for n in range(self.N):
        for trial in range(nb_trials_max):
          sample[n] = self.sample_proposal(nb_trials_max)
          phi[n] = features3d(self.N, np.atleast_2d(sample[n]).T)
          K_xx = phi[n].dot(phi[n]) 
          phi[n] -= phi[:n].dot(phi[n]).dot(phi[:n])
          schur = phi[n].dot(phi[n])
          if np.random.random() < schur / K_xx:
            phi[n] /= np.sqrt(schur)
            break
        else:
          print('conditional x_{} | x_1,...,x_{}, rejection fails after {} proposals'.format(n + 1, n, trial))
      return sample

class QuadratureIncompleteHarmonicEnsemble3d(HarmonicEnsemble3d):
  '''
  Perform the quadrature with samples from the incomplete harmonic ensemble in 3d (S^2)

  N: int, number of points to project onto
  '''

  def __init__(self, N):
    super().__init__(N)


  def set_nodes_and_weights(self,nb_trial_max):
    '''
      Compute the nodes and weights for the incomplete harmonic ensemble quadrature in 3d
    '''
    nodes = self.harmonic_ensemble(nb_trial_max)
    K_xx = np.einsum('ij,ji->i', features3d(self.N,nodes.T), features3d(self.N,nodes.T).T)
    weights = 1/K_xx
    return nodes, weights


  def integrate(self, fun, nb_trial_max) :
    '''
     Evaluate the quadrature on the points sampled with the corresponding weights
      
     fun: function to integrate
    '''
    nodes, weights = self.set_nodes_and_weights(nb_trial_max)
    return weights @ fun(nodes.T)
  

class QuadratureRQMCRepelled():

   '''
   Perform the quadrature with randomized spiral points (on S^2) that are repelled, mostly for theoretical uses since it increases the variance

   N: int, number of points to sample
   epsilon: real, repulsion parameter
   '''

   def __init__(self,N, epsilon):
        self.N, self.spiral_points, self.epsilon = N, generate_spiral_points(N), epsilon
        self.dim = 3
    
   def randomized_spiral_points(self) :
        '''
        Randomize the spiral points by applying a single random rotation to all of the points
        '''
        random_matrix = scipy.stats.ortho_group.rvs(3)
        return np.dot(random_matrix,self.spiral_points).T
    
   def repelled_qmc(self):
      '''
      Repell the randomized spiral points
      '''
      sample = self.randomized_spiral_points()
      pairwise_squared_norms = 2 - 2*(sample @ sample.T)
      differences = np.subtract.outer(sample, sample) 
      differences = np.diagonal(differences, axis1 = 1, axis2 = 3)
      scaled_differences = differences / pairwise_squared_norms[:, :, np.newaxis]**(self.dim/2.0)
      scaled_differences = np.nan_to_num(scaled_differences) 
      rep_epsilon = sample + self.epsilon * np.add.reduce(scaled_differences, axis=1)
      rep_epsilon /= np.linalg.norm(rep_epsilon, axis=1)[:,np.newaxis] 
      return rep_epsilon
   

   def set_nodes_and_weights(self):
        '''
        Compute the nodes and weights for the corresponding quadrature method
        '''
        nodes = self.repelled_qmc()
        weights = (1/self.N * np.ones([1,self.N])).flatten()
        return nodes , weights

    
   def integrate(self,fun):
        '''
        Evaluate the quadrature on the points sampled with the corresponding weights
      
        fun: function to integrate
        '''
        nodes, weights = self.set_nodes_and_weights()
        return quadrature(weights, nodes.T, fun)
   




#IV Methods that only work on the circle (S^1)
    
class QuadratureRegularGrid2d:
    '''
    Compute the quadrature by using a regular grid on [0,2\pi), applying a randomized translation and then mapping them on the circle

    N: int, number of points to project onto
    '''
   
    def __init__(self, N) :
        self.N= N
    
    def set_nodes_and_weights(self):
       '''
       Create the regular randomized grid with uniform weights and map the nodes on S^1
       '''
       args = np.linspace(0,2*np.pi, self.N) + 2 * np.pi * np.random.uniform()
       args += + 2 * np.pi * np.random.uniform()
       nodes = np.zeros((self.N,2))
       nodes[:,0], nodes[:,1] = np.cos(args), np.sin(args)
       return nodes, (1/self.N * np.ones([1,self.N])).flatten()
    
    def integrate(self,fun): 
        '''
        Evaluate the quadrature on the points sampled with the corresponding weights
      
        fun: function to integrate
        '''
        nodes, weights = self.set_nodes_and_weights()
        return quadrature(weights, nodes.T, fun)


class QuadratureCUE:
   '''
   Perform the quadrature on the circle (S^1) using the CUE (harmonic ensemble on S^1)

   N: int, number of directions to project onto
   '''
   
   def __init__(self,N):
      self.N = N 

   def set_nodes_and_weights(self):
      '''
      Sample the nodes from the CUE and compute the weights
      '''
      U = scipy.stats.unitary_group.rvs(dim=self.N)
      nodes = np.linalg.eig(U)[0]
      X, Y = nodes.real, nodes.imag
      points = np.zeros((2,self.N))
      points[0, :], points[1, :] = X ,Y
      return points.T, (1/self.N * np.ones([1,self.N])).flatten()
   
   def integrate(self,fun): 
       '''
       Evaluate the quadrature on the points sampled with the corresponding weights
      
       fun: function to integrate
       '''
       nodes, weights = self.set_nodes_and_weights()
       return quadrature(weights, nodes.T, fun)
  
   


