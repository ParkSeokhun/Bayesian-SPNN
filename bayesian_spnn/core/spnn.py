import numpy as np
from scipy.special import expit

sigmoid = expit     # FIX: overflow-safe 1/(1+exp(-x))

# centering measure mu_j for every ASPNN created from now on (SPNNS.__init__ sets it from config['measure'])
MEASURE = "empirical"

class ASPNN:
    def __init__(self, var, data, b: float, gamma: float):
        # 여기서 data는 우리의 train data여야만 함! c를 구하기 위해서 data를 받는 것이기 때문!
        self.variable = var     # 0 이상의 정수
        self.b = b              
        self.gamma = gamma      
        self.used_measure = MEASURE     # "empirical" (default) or "uniform" (Lebesgue on [0,1]); set via config['measure']
        
        #scale_const로 basis 의 signal을 억지로 키우는 용도.
        self.scale_const = 10.0
        # self.bin_function = bin_function
        
        #For empirical 
        if self.used_measure == "empirical":
            x = data[:, self.variable]
            sig_x = sigmoid((x-self.b)/self.gamma)
            new_x = self.scale_const * sig_x * (1 - sig_x)
            
            self.c = np.mean(new_x)     

    def forward(self, data: np.ndarray) -> np.ndarray:
        x = data[:, self.variable]
        
        sig_x = sigmoid((x-self.b)/self.gamma)
        new_x = self.scale_const * sig_x * (1 - sig_x)
        
        #FIXME:20260206
        #Probability measure 가 uniform일때
        if self.used_measure == "uniform":
           id_const = self.gamma * ( sigmoid((1-self.b)/self.gamma) - sigmoid(-self.b/self.gamma) )
           id_const *= self.scale_const
        else:
            id_const = self.c
            
        result = new_x - id_const
    
        return result                               # (n,)

    # forward 결과를 b에 대해 미분한 것. (A.2.1.의 마지막 부분)
    def b_score_function(self, data: np.ndarray) -> np.ndarray :
        x = data[:, self.variable]
        sig_x = sigmoid((x-self.b)/self.gamma)      # (n,)
        
        #FIXME:20260206
        x_term = -(1/self.gamma) * sig_x * (1 - sig_x) * ( 1- 2 * sig_x)
        x_term *= self.scale_const 
        
        if self.used_measure == "uniform":
            # FIX: d/db [gamma*(sig((1-b)/g) - sig(-b/g))] = sig'(-b/g) - sig'((1-b)/g)
            u0 = -self.b/self.gamma; u1 = (1-self.b)/self.gamma
            id_const = sigmoid(u0) * (1 - sigmoid(u0))
            id_const -= sigmoid(u1) * (1 - sigmoid(u1))
            id_const *= self.scale_const
        else:
            id_const = np.mean(x_term)
            
        return x_term - id_const
    
    # forward 결과를 gamma에 대해 미분한 것. (A.2.2.의 G 바로 위)
    def gamma_score_function(self, data: np.ndarray) -> np.ndarray:
        x = data[:, self.variable]
        sig_x = sigmoid((x-self.b)/self.gamma)      # (n,)
  
        #FIXME:20260206
        #Uniform
        x_term = (self.b - x) / (self.gamma**2)
        x_term *= sig_x * (1 - sig_x) * ( 1- 2 * sig_x)
        x_term *= self.scale_const 

        if self.used_measure == "uniform":
            # FIX: d/dgamma [gamma*(sig(u1) - sig(u0))], u0=-b/g, u1=(1-b)/g
            #    = sig(u1) - sig(u0) - u1*sig'(u1) + u0*sig'(u0)   (no x dependence)
            u0 = -self.b/self.gamma; u1 = (1-self.b)/self.gamma
            s0 = sigmoid(u0); s1 = sigmoid(u1)
            id_const = (s1 - s0) - u1 * s1 * (1 - s1) + u0 * s0 * (1 - s0)
            id_const *= self.scale_const
        else:
            id_const = np.mean(x_term)
        
        return x_term - id_const
    
    # input이 data의 모든 column이 아니고, self.variable에 해당되는 array가 들어온 경우
    ## stability score 계산 때문에..... 0827 추가
    def component_forward(self, var_array: np.ndarray) -> np.ndarray:
        var_array = var_array.squeeze()     # (n,)
        assert var_array.ndim == 1
        # new_x = sigmoid((var_array - self.b)/self.gamma)
        # new_x1 = sigmoid((self.b - var_array)/self.gamma)
        # result = self.c * new_x + new_x1            # (n,)
        
        sig_x = sigmoid((var_array-self.b)/self.gamma)
        #FIXME:20260206
        new_x = sig_x * (1 - sig_x)
        new_x *= self.scale_const 
        #Probability measure 가 uniform일때
        if self.used_measure == "uniform":
            id_const = self.gamma * ( sigmoid((1-self.b)/self.gamma) - sigmoid(-self.b/self.gamma) )
            id_const *= self.scale_const 
        else:
            # FIX: use the train-data constant (same as forward), not the mean of the given input
            id_const = self.c

        result = new_x - id_const    

        return result


# 전체 모델은 T_max개의 SPNN 객체로 구성됨
class SPNN:
    def __init__(self, p: int, y_dist: str, structure: list[ASPNN]=None, height = 0. , z: int=1):
        self.variables = np.arange(p)      # 현재 사용 가능한  variable 인덱스 array
        self.y_dist = y_dist
        self.structure = structure if structure is not None else []      # list[ASPNN]
        self.height = height
        self.z = z

        if not self.structure:
            root_height = 0.0
            self.height = root_height

    def prod_structure(self, data: np.ndarray) -> np.ndarray:
        result = np.ones((data.shape[0],))
        if self.structure:
            for aspnn in self.structure:
                tmp_result = aspnn.forward(data)            # (n,)
                result = np.column_stack((result, tmp_result))
            result = np.prod(result, axis = 1)
        else :
            result = np.zeros((data.shape[0],))
        return result

    def log_likelihood(self, lambda_t: np.ndarray, data: np.ndarray, y:np.ndarray, nui = None) -> float:
        """
        Likelihood Ratio 구할 때 사용하기 때문에 cancel out 되는 term은 제외하고 계산. 따라서 실제 likelihood와는 다름.
        """
        # lambda_t \in \mathbb{R}^n
        forward_t = lambda_t + self.height * self.z * self.prod_structure(data)
        if self.y_dist == 'normal':
            assert nui['sigma2']
            var_error = nui['sigma2']
            # y ~ N(forward_t, var_error)
            log_likelihood = -np.sum((y - forward_t)**2).item()/(2*var_error)
            
        elif self.y_dist == 'poisson':
            # y ~ Poisson(exp(forward_t))
            # forward_t += nui
            log_likelihood = np.sum(y * forward_t - np.exp(forward_t)).item()
        
        elif self.y_dist == 'ber':
            # y ~ Ber(exp(forward_t)/(1+exp(forward_t)))
            # forward_t += nui
            log_likelihood = np.sum(y*forward_t - np.logaddexp(0, forward_t)).item()     # FIX: stable log(1+e^f)

        return log_likelihood

    def height_score_function(self, lambda_t: np.ndarray, data: np.ndarray, y: np.ndarray, nui = None) -> float:
        """
        log likelihood를 beta (height)에 대해 미분한 것. height update 시 사용됨.
        """
        spline = self.prod_structure(data)                      # (n,)
        forward_t = lambda_t + self.height * self.z * spline    # (n,)
        # print(f'y shape : {y.shape}, spline shape : {spline.shape}')
        if self.y_dist == 'normal':
            assert nui['sigma2']
            var_error = nui['sigma2']
            height_score = np.sum((y - forward_t) * spline).item()/var_error    # scalar
            height_score *= self.z
            
        elif self.y_dist == 'poisson':
            # forward_t += nui
            height_score = np.sum(y * spline - np.exp(forward_t) * spline).item()       # scalar
            height_score *= self.z
        
        elif self.y_dist == 'ber':
            # forward_t += nui
            # FIX: e^f/(1+e^f) -> nan when f is large; use sigmoid
            height_score = np.sum(y * spline - spline * sigmoid(forward_t))
            height_score *= self.z                                              # scalar

        return height_score
    
    def b_gamma_score_function(self, lambda_t: np.ndarray, data: np.ndarray, y: np.ndarray, nui = None):
        cur_bs = np.array([aspnn.b for aspnn in self.structure])
        cur_gammas = np.array([aspnn.gamma for aspnn in self.structure])
        assert cur_bs.shape[0] == cur_gammas.shape[0]

        d = cur_bs.shape[0]
        assert d > 0

        if not self.z :
            bs_score = np.zeros((d,))
            gammas_score = np.zeros((d,))
            return bs_score, gammas_score
        
        basis = np.ones((data.shape[0], d))
        for idx, aspnn in enumerate(self.structure):
            basis[:, idx] = aspnn.forward(data)
        
        # A.2.1. vector v
        m = lambda_t + self.forward(data)
        if self.y_dist == 'normal':
            first_term = (y - m)/nui['sigma2']
        elif self.y_dist == 'poisson':
            first_term = y - np.exp(m)
        elif self.y_dist == 'ber' :
            first_term = y - sigmoid(m)
        else :
            NotImplementedError
        
        for idx, aspnn in enumerate(self.structure):
            b_score_idx = aspnn.b_score_function(data)                  # (n,) - A.2.1. B의 idx 번째 column
            gamma_score_idx = aspnn.gamma_score_function(data)          # (n,) - A.2.2. G의 idx 번째 column
            
            # A.2.1. S의 idx 번째 column
            if d > 1 :
                idx_mask = np.arange(d) != idx                          # (d,)
                basis_idx = np.prod(basis[:, idx_mask], axis = 1)       # (n,)
            else :
                basis_idx = np.ones((data.shape[0],))                   # (n,)

            if idx == 0:
                b_second_term = b_score_idx * basis_idx
                b_second_term = b_second_term.reshape((-1, 1))          # (n, 1)

                gamma_second_term = gamma_score_idx * basis_idx
                gamma_second_term = gamma_second_term.reshape((-1, 1))      # (n, 1)
            else :
                b_second_term = np.column_stack((b_second_term, b_score_idx * basis_idx))               # (n, d)
                gamma_second_term = np.column_stack((gamma_second_term, gamma_score_idx * basis_idx))   # (n, d)
        # B \circ S, G \circ S 구한 것        

        bs_score = first_term.reshape((1, -1)) @ b_second_term        # (1, n) @ (n, d) -> (1, d)
        bs_score = bs_score.squeeze() * self.height * self.z          # (d,)

        gammas_score = first_term.reshape((1, -1)) @ gamma_second_term      # (1, n) @ (n, d) -> (1, d)
        gammas_score = gammas_score.squeeze() * self.height * self.z        # (d,)
        #### warning : model.py에서는 여기에다가 뒤에 log prior 미분한것 더해줘야함!!!! (gamma만)

        return bs_score, gammas_score


    def forward(self, data: np.ndarray) -> np.ndarray:
        result = self.prod_structure(data) * self.height * self.z    # (n,)
        return result

