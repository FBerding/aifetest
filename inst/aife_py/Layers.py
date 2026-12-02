# This file is part of the R package "aifeducation".
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License version 3 as published by
# the Free Software Foundation.
#
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>

import torch 
import numpy as np
import math
import safetensors

from .Normalizers import get_layer_normalization
from .Normalizers import identity_layer

from .DistanceFunctions import CosineDistance

from .Activations import get_act_fct
from .CLSUtils import get_SeqLen_from_mask, get_FeatureMask_from_mask



# Masking Layer------------------------------------------------------------------
# Layer for generating masking tensors
# Returns a list with the following tensors
# * Input tensor
# * mask_times Mask on the level of complete sequences shape (Batch, Times)
# True indicates that the sequence or is padded. If True these values should not be part 
# of further computations
class masking_layer(torch.nn.Module):
  def __init__(self,pad_value):
    super().__init__()
    if isinstance(pad_value, torch.Tensor):
        self.register_buffer("pad_value",pad_value.clone().float())
    else:
        self.register_buffer("pad_value",torch.tensor(pad_value,dtype=torch.float))
  def forward(self,x):
    features = x.size(-1)  # Bleibt als Python-Skalar/Symbol für den Compiler intakt
    time_sums = torch.sum(x, dim=2)
    condition = (time_sums == (features * self.pad_value))
    return x, condition.detach()

#Dropout layer with mask
class layer_dropout_with_mask(torch.nn.Module):
  def __init__(self,p=0.2, pad_value=-100):
      super().__init__()
      self.p=p
      self.dropout_layer=torch.nn.Dropout(p=self.p)
      
      if isinstance(pad_value, torch.Tensor):
          #self.pad_value = pad_value.detach().float()
          self.register_buffer("pad_value",pad_value.clone().float())
      else:
          #self.pad_value = torch.tensor(pad_value,dtype=torch.float)
          self.register_buffer("pad_value",torch.tensor(pad_value,dtype=torch.float))
        
  def forward(self,x,mask_times):
    y=self.dropout_layer(x)
    y_padded=torch.where(get_FeatureMask_from_mask(mask_times,y.size(2)),self.pad_value,y)
    return y_padded,mask_times


#Residual Connection layer----------------------------------------------------
class layer_residual_connection(torch.nn.Module):
    def __init__(self, type="None", pad_value=-100):
        super().__init__()
        self.type = type
        if isinstance(pad_value, torch.Tensor):
            self.register_buffer("pad_value", pad_value.clone().float())
        else:
            self.register_buffer("pad_value", torch.tensor(pad_value, dtype=torch.float))

        if self.type == "ResidualGate":
            self.gate_param = torch.nn.Parameter(torch.ones(1))
            
        # 0 = None, 1 = Addition, 2 = ResidualGate
        type_mapping = {"None": 0, "Addition": 1, "ResidualGate": 2}
        self.type_mode = type_mapping.get(type, 0)
      
    def forward(self, x, y, mask_times):
        if self.type_mode == 0:
            return y, mask_times
        if self.type_mode == 1:
            z = x + y
        else:  # self.type_mode == 2 ("ResidualGate")
            weight = torch.sigmoid(self.gate_param)
            z = (1.0 - weight) * x + weight * y
        mask_features = mask_times.unsqueeze(-1)
        z = torch.where(mask_features, self.pad_value, z)
        return z, mask_times



#Blockwise orthogonal dense layer----------------------------------------------
#Function required for block_orth_dense to speed up comutations via vmap
def apply_weights_pair_orth_dense(x, weights):
  return torch.matmul(x,weights)

# Input size must be equal or greater as output_size
# Forward pass takes rensors of shape (any, input_size) and returns (any, output_size)
# Layer is suggested in 
#Li, X., Chang, D., Ma, Z., Tan, Z.‑H., Xue, J.‑H., Cao, J., Yu, J. & Guo, J. (2020). 
#OSLNet: Deep Small-Sample Classification With an Orthogonal Softmax Layer. 
#IEEE Transactions on Image Processing, 29, 6482–6495. https://doi.org/10.1109/TIP.2020.2990277
class pairwise_orthogonal_dense(torch.nn.Module):
    def __init__(self, input_size, output_size, bias=False, pre_dense=False, device=None, dtype=None):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.bias = bias
        self.pre_dense = pre_dense
        
        self.n_params_ratio = math.floor(self.input_size / self.output_size)
        self.n_params_residual = self.input_size - (self.n_params_ratio * self.output_size)
        self.n_params = self.input_size  

        self.weight = torch.nn.Parameter(torch.rand(self.n_params, device=device, dtype=dtype))
        
        if self.bias:
            self.beta = torch.nn.Parameter(torch.zeros(self.output_size, device=device, dtype=dtype))
        
        if self.pre_dense:
            self.dense_layer = torch.nn.Linear(
                in_features=self.input_size, 
                out_features=self.input_size, 
                bias=self.bias, 
                device=device, 
                dtype=dtype
            )
            
        design_matrix = torch.zeros((self.input_size, self.output_size), device=device, dtype=dtype)
        range_start = 0
        residual_counter = 1
        for j in range(0, self.output_size):
            if residual_counter <= self.n_params_residual:
                range_end = range_start + self.n_params_ratio + 1
                residual_counter += 1
            else:
                range_end = range_start + self.n_params_ratio
            for i in range(range_start, range_end):
                design_matrix[i, j] = 1
            range_start = range_end
            
        self.register_buffer("design_matrix", design_matrix)
        
        if self.pre_dense:
            self._forward_fn = self._forward_with_pre_dense
        else:
            self._forward_fn = self._forward_standard

    def _get_weights_design(self):
        return self.design_matrix * self.weight[:, None]

    def _forward_standard(self, x):
        weights_design = self._get_weights_design()
        y = torch.matmul(x, weights_design)
        if self.bias:
            y = y + self.beta
        return y

    def _forward_with_pre_dense(self, x):
        x = self.dense_layer(x)
        return self._forward_standard(x)

    def forward(self, x):
        return self._forward_fn(x)

#FlattenLayer with Mask--------------------------------------------------------
class flatten_layer_with_mask(torch.nn.Module):
    def __init__(self, pad_value):
        super().__init__()
        if isinstance(pad_value, torch.Tensor):
            self.register_buffer("pad_value", pad_value.clone().float())
        else:
            self.register_buffer("pad_value", torch.tensor(pad_value, dtype=torch.float))
        self.flatten = torch.nn.Flatten(start_dim=1, end_dim=-1)

    def forward(self, x, mask_times):
        y = self.flatten(x)
        mask_features = mask_times.unsqueeze(-1)
        mask_flatten = self.flatten(mask_features)
        y = torch.where(mask_flatten, self.pad_value, y)
        return y, mask_flatten
    

#DenseLayer_with_mask-----------------------------------------------------------
#Dense layer that can handel masked sequences
# Returns a list with the following tensors
# * Input tensor
# * Sequence length of the tensors shape (Batch)
# * mask_times Mask on the level of complete sequences shape (Batch, Times)
# * mask_features Mask on the level of single features shape (Bath, Times, Features)
# True indicates that the sequence or is padded. If True these values should not be part 
# of further computations. mask_features is adapted to the new output size
class dense_layer_with_mask(torch.nn.Module):
  def __init__(self,input_size,output_size,times,pad_value,connection_type="Regular",act_fct="ELU",normalization_type="LayerNorm",dropout=0.0,bias=True,parametrizations="None",device=None, dtype=None,residual_type="None",identity_mode=False):
    super().__init__()
    
    self.input_size=input_size
    self.output_size=output_size
    self.connection_type=connection_type
    if isinstance(pad_value, torch.Tensor):
        self.register_buffer("pad_value",pad_value.clone().float())
    else:
        self.register_buffer("pad_value",torch.tensor(pad_value,dtype=torch.float))
    self.times=times
    self.dropout=dropout
    self.bias=bias
    self.parametrizations=parametrizations
    self.act_fct_name=act_fct
    self.normalization_layer=get_layer_normalization(
      name=normalization_type,
      times=self.times,
      features=self.output_size,
      pad_value= self.pad_value,
      eps=1e-5)
    
    if identity_mode:
      self.dense=torch.nn.Identity()
    else:  
      if self.connection_type=="Regular":
        self.dense=torch.nn.Linear(
                in_features=self.input_size,
                out_features=self.output_size,
                bias=self.bias,
                device=device, 
                dtype=dtype
                )
      elif self.connection_type=="PairwiseOrthogonal":
        self.dense=pairwise_orthogonal_dense(
          input_size=self.input_size,
          output_size=self.output_size,
          bias=self.bias,
          device=device, 
          dtype=dtype
          )
    if self.parametrizations=="OrthogonalWeights":
      torch.nn.utils.parametrizations.orthogonal(module=self.dense, name='weight',orthogonal_map="matrix_exp")
    elif self.parametrizations=="WeightNorm":
      torch.nn.utils.parametrizations.weight_norm(module=self.dense, name='weight', dim=0)
    elif self.parametrizations=="SpectralNorm":
      torch.nn.utils.spectral_norm(module=self.dense, name='weight', n_power_iterations=1, eps=1e-12, dim=None)
    
    self.act_fct=get_act_fct(self.act_fct_name,input_dim=self.input_size,output_dim=self.output_size)
    
    if self.dropout>0:
      self.dropout=layer_dropout_with_mask(p=self.dropout,pad_value=self.pad_value)
    else:
      self.dropout=identity_layer(pad_value=self.pad_value,apply_masking=True)
    
    self.residual_connection=layer_residual_connection(residual_type,self.pad_value)  

  def forward(self,x,mask_times):
    # Pre-layer normalization
    x_norm,mask_times=self.normalization_layer(x,mask_times)
    y=self.dense(x_norm)
    if self.act_fct_name=="SwiGLU":
      y=self.act_fct(y,x_norm)
    else:  
      y=self.act_fct(y)
    y,mask_times=self.dropout(x=y,mask_times=mask_times)
    y,mask_times=self.residual_connection(x=x,y=y,mask_times=mask_times)
    #y,mask_times=self.turning_layer(y,mask_times)
    return y,mask_times

# Pooling Layer================================================================
#Extreme Pooling
#This layer provides different types of pooling. If pooling_type='max' it conductes
#a max pooling, if 'min' it conductes a min pooling, and if 'min_max' it combines both.
#In the last case the first half of tensors is for the max features and the second half
#for the min features.
#Input args:
#pooling_type: string Pooling type
#
#Returns a tensor with shape (Batch,Features) for "Min" and "Max" representing the min/max values over time 
#for every feature. If pooling type ="MinMax" shape is (Batch, 2*Features).
#Padding values cannot occure in the features and are not considered.
class exreme_pooling_over_time(torch.nn.Module):
    def __init__(self, times, features, pad_value, pooling_type="Max"):
        super().__init__()
        self.features = features
        self.kernel_size_times = times
        self.kernel_size_features = 1
        self.pooling_type = pooling_type

        if isinstance(pad_value, torch.Tensor):
            self.register_buffer("pad_value", pad_value.clone().float())
        else:
            self.register_buffer("pad_value", torch.tensor(pad_value, dtype=torch.float))
            
        self.n_filter_max = (self.features + 1) // 2
        self.n_filter_min = self.features - self.n_filter_max

        # 0: Max, 1: Min, 2: MinMax, 3: Average, 4: WeightedAverage
        type_mapping = {"Max": 0, "Min": 1, "MinMax": 2, "Average": 3, "WeightedAverage": 4}
        self.pool_mode = type_mapping.get(pooling_type, 0)

        if self.pool_mode in (0, 1, 2):
            self.pool_layer = torch.nn.MaxPool2d(
                kernel_size=(self.kernel_size_times, self.kernel_size_features), 
                stride=None, 
                padding=0, 
                dilation=1, 
                return_indices=False, 
                ceil_mode=False
            )
        if self.pool_mode == 4:
            self.weights = torch.nn.Parameter(torch.rand((1, times, 1)))
            self.softmax = torch.nn.Softmax(dim=1)

    def forward(self, x, mask_features):
        # 0: Max pooling ---
        if self.pool_mode == 0:
            return torch.squeeze(self.pool_layer(x), dim=1)

        #  1: Min pooling ---
        elif self.pool_mode == 1:
            tmp = torch.where(mask_features, self.pad_value, -x)
            return torch.squeeze(-self.pool_layer(tmp), dim=1)

        #  2: MinMax pooling ---
        elif self.pool_mode == 2:
            result_max = torch.squeeze(self.pool_layer(x), dim=1)
            tmp = torch.where(mask_features, self.pad_value, -x)
            result_min = torch.squeeze(-self.pool_layer(tmp), dim=1)
            return torch.cat((result_max, result_min), dim=1)
        
        #  3 & 4: Average-based poolings ---
        else:
            active = ~mask_features
            seq_len = torch.clamp(torch.sum(active, dim=1), min=1.0)
            
            if self.pool_mode == 3:  # Average
                result_avg = torch.sum(active * x, dim=1)
                return result_avg / seq_len
                
            else:  # self.pool_mode == 4 (WeightedAverage)
                w = torch.where(mask_features, float("-Inf"), self.weights)
                w = self.softmax(w)
                result_avg = torch.sum(w * active * x, dim=1)
                return result_avg / seq_len

# Pooling over features
#Expects tensor of shape (Batch, Features)
#Returns tensor of shape (Bath, output_size)
class layer_adaptive_extreme_pooling_1d(torch.nn.Module):
    def __init__(self, output_size, pooling_type="Max"):
        super().__init__()
        
        self.output_size = output_size
        self.pooling_type = pooling_type
        
        self.n_out_max = math.ceil(self.output_size / 2)
        self.n_out_min = self.output_size - self.n_out_max
        
        if self.pooling_type == "Max":
            self._forward_fn = self._forward_max
        elif self.pooling_type == "Min":
            self._forward_fn = self._forward_min
        else:
            self._forward_fn = self._forward_extreme

    def _forward_max(self, x):
        return torch.topk(x, k=self.output_size, dim=1, largest=True, sorted=True)[0]

    def _forward_min(self, x):
        return torch.topk(x, k=self.output_size, dim=1, largest=False, sorted=True)[0]

    def _forward_extreme(self, x):
        tmp_max = torch.topk(x, k=self.n_out_max, dim=1, largest=True, sorted=True)[0]
        tmp_min = torch.topk(x, k=self.n_out_min, dim=1, largest=False, sorted=True)[0]
        return torch.cat((tmp_max, tmp_min), dim=1)

    def forward(self, x):
        return self._forward_fn(x)

#n-Gram-Convolution
#This layer performs a n-gram convolution. The n-gram is determinted by parameter
#kernel_size_times. 
#Input args:
#kernel_size_times: int Length of the filter for the dimension times. Can be interpreted as n-gram.
#times: int Maximum length of the sequence
#features: int Number of features
# Returns a list with the following tensors
# * output tensor of shpae (Batch, Times, n_filter)
# * Sequence length of the tensors shape (Batch)
# * mask_times Mask on the level of complete sequences shape (Batch, Times)
# * mask_features Mask on the level of single features shape (Bath, Times, Features)
# True indicates that the sequence or is padded. If True these values should not be part 
# of further computations. mask_features is adapted to the new output size
#
class layer_n_gram_convolution(torch.nn.Module):
  def __init__(self, kernel_size_times, times, pad_value, n_filter, features, device=None, dtype=None,bias=True,parametrizations="None",act_fct="ELU"):
    super().__init__()
    self.times=times
    self.features=features
    self.parametrizations=parametrizations
    self.n_filters=n_filter
    if isinstance(pad_value, torch.Tensor):
        #self.pad_value = pad_value.detach().float()
        self.register_buffer("pad_value",pad_value.clone().float())
    else:
        #self.pad_value = torch.tensor(pad_value,dtype=torch.float)
        self.register_buffer("pad_value",torch.tensor(pad_value,dtype=torch.float))
    self.act_fct_name=act_fct

    self.kernel_size_times=kernel_size_times
    self.kernel_size_features=features
    self.stride=1
    self.dilation=1
    self.device=device 
    self.dtype=dtype
    self.bias=bias
    
    self.padding=self.calc_padding()
    
    self.conv_layer=torch.nn.Conv2d(
      in_channels=1, 
      out_channels=self.n_filters, 
      kernel_size=(kernel_size_times,self.kernel_size_features),
      stride=self.stride, 
      padding=0, 
      dilation=self.dilation, 
      groups=1, 
      bias=self.bias, 
      padding_mode='zeros',
      device=self.device, 
      dtype=self.dtype)
    self.act_fct=get_act_fct(
      self.act_fct_name,
      input_dim=self.kernel_size_features,
      output_dim=self.kernel_size_features
    )
    
    
    if self.parametrizations=="OrthogonalWeights":
      torch.nn.utils.parametrizations.orthogonal(module=self.conv_layer, name='weight',orthogonal_map="matrix_exp")
    elif self.parametrizations=="WeightNorm":
      torch.nn.utils.parametrizations.weight_norm(module=self.conv_layer, name='weight', dim=0)
    elif self.parametrizations=="SpectralNorm":
      torch.nn.utils.spectral_norm(module=self.conv_layer, name='weight', n_power_iterations=1, eps=1e-12, dim=None)
  
  def forward(self, x,mask_times):
    mask_features=get_FeatureMask_from_mask(mask_times,x.size(2))
    y=x*(~mask_features)
    y=torch.unsqueeze(y,dim=1)
    y=torch.nn.functional.pad(input=y,pad=self.padding,value=0)
    y=self.conv_layer(y)
    y=torch.squeeze(y,dim=3)
    y=torch.permute(input=y,dims=(0,2,1))
    y=self.act_fct(y)
    #Insert padding
    y_padded=torch.where(get_FeatureMask_from_mask(mask_times,self.n_filters),self.pad_value,y)
    return y_padded,mask_times
    
  def calc_padding(self):
    padding_times=self.kernel_size_times-self.stride
    return 0,0,0,padding_times

#Multiple_n_gram_convolution
#n-Gram-Convolution
#This layer performs a n-gram convolution. The n-gram is determinted by parameter
#ks_min and ks_max. 
#Input args:
#kernel_size_times: int Length of the filter for the dimension times. Can be interpreted as n-gram.
#times: int Maximum length of the sequence
#features: int Number of features
# Returns a list with the following tensors
# * output tensor of shpae (Batch, Times, Features)
# The different sizes of n-grams determined with ks_min and ks_max are distrbuted equall in the resulting tensor.
# Every n-gram gets features/(ks_max-ks_min+1) features.
# * Sequence length of the tensors shape (Batch)
# * mask_times Mask on the level of complete sequences shape (Batch, Times)
# * mask_features Mask on the level of single features shape (Bath, Times, Features)
# True indicates that the sequence or is padded. If True these values should not be part 
# of further computations. 
#
class layer_mutiple_n_gram_convolution(torch.nn.Module):
  def __init__(self, ks_min, ks_max, times, features, pad_value, bias=True, dropout=0.1, 
               parametrizations="None", device=None, dtype=None, act_fct_name="ELU", 
               residual_type="ResidualGate", normalization_type="LayerNorm"):
      super().__init__() 
      
      self.ks_min = ks_min
      self.ks_max = ks_max
      self.num_n_grams = ks_max - ks_min + 1
      self.features = features
      self.times = times
      self.bias = bias
      self.parametrizations = parametrizations
      self.act_fct_name = act_fct_name

      if isinstance(pad_value, torch.Tensor):
          self.register_buffer("pad_value", pad_value.clone().float())
      else:
          self.register_buffer("pad_value", torch.tensor(pad_value, dtype=torch.float))

      self.filters_per_ks = self.features // self.num_n_grams
      assert self.filters_per_ks >= 1, "filters per n-gram must be at least 1"
      residual_filters = self.features - self.filters_per_ks * self.num_n_grams + self.filters_per_ks
      
      self.conv_layers = torch.nn.ModuleList()
      self.padding_tuples = []  
      
      for i in range(self.ks_min, self.ks_max + 1):
          tmp_n_filters = residual_filters if (i == self.ks_min) else self.filters_per_ks
          conv = torch.nn.Conv1d(
              in_channels=self.features, 
              out_channels=tmp_n_filters, 
              kernel_size=i,
              stride=1, 
              padding=0, 
              dilation=1, 
              groups=1, 
              bias=self.bias, 
              padding_mode='zeros',
              device=device, 
              dtype=dtype
          )

          if self.parametrizations == "OrthogonalWeights":
              torch.nn.utils.parametrizations.orthogonal(module=conv, name='weight', orthogonal_map="matrix_exp")
          elif self.parametrizations == "WeightNorm":
              torch.nn.utils.parametrizations.weight_norm(module=conv, name='weight', dim=0)
          elif self.parametrizations == "SpectralNorm":
              torch.nn.utils.spectral_norm(module=conv, name='weight', n_power_iterations=1, eps=1e-12, dim=None)
              
          self.conv_layers.append(conv)

          padding_times = i - 1
          self.padding_tuples.append((0, padding_times))
      
      self.act_fct = get_act_fct(
          self.act_fct_name,
          input_dim=self.features,
          output_dim=self.features
      )
      
      self.normalization_layer = get_layer_normalization(
          name=normalization_type,
          times=self.times,
          features=self.features,
          pad_value=self.pad_value,
          eps=1e-5
      )
      
      if dropout > 0:
          self.dropout = layer_dropout_with_mask(p=dropout, pad_value=self.pad_value)
      else:
          self.dropout = identity_layer(pad_value=self.pad_value, apply_masking=True)
          
      self.residual_connection = layer_residual_connection(residual_type, self.pad_value) 
    
  def forward(self, x, mask_times):
      # Pre-layer normalization
      x_norm, mask_times = self.normalization_layer(x=x, mask_times=mask_times)
      mask_features = mask_times.unsqueeze(-1)
      
      x_zeros = torch.where(mask_features, 0.0, x_norm)
      x_transposed = x_zeros.permute(0, 2, 1)

      outputs = []
      for idx, conv in enumerate(self.conv_layers):
          pad_y = torch.nn.functional.pad(x_transposed, self.padding_tuples[idx], value=0.0)
          y_layer = conv(pad_y).permute(0, 2, 1) #(B, T, n_filters)
          y_layer = torch.where(mask_features, self.pad_value, y_layer)
          outputs.append(y_layer)
      y = torch.cat(outputs, dim=2)
      y = self.act_fct(y)
      y, mask_times = self.dropout(x=y, mask_times=mask_times)
      y, mask_times = self.residual_connection(x=x, y=y, mask_times=mask_times)
      return y, mask_times

#Pack and unpack layers
class layer_pack_and_masking(torch.nn.Module):
  def __init__(self):
    super().__init__()
  
  def forward(self,x,mask_times):
    mask_features=get_FeatureMask_from_mask(mask=mask_times,num_features=x.size(2))
    y=torch.where(mask_features,0.0,x)
    return y, mask_times

class layer_unpack_and_masking(torch.nn.Module):
  def __init__(self,sequence_length,pad_value):
    super().__init__()
    if isinstance(pad_value, torch.Tensor):
        self.register_buffer("pad_value",pad_value.clone().float())
    else:
        self.register_buffer("pad_value",torch.tensor(pad_value,dtype=torch.float))
    
  def forward(self,x,mask_times):
    mask_features=get_FeatureMask_from_mask(mask=mask_times,num_features=x.size(2))
    y=torch.where(mask_features,self.pad_value,x)
    return y,mask_times

#layer transformer_encoder_fourier 
class layer_fourier_transformation(torch.nn.Module):
  def __init__(self):
    super().__init__()
    
  def forward(self,x):
    fourier_batch=torch.vmap(func=torch.fft.fft2,in_dims=0,out_dims=0)
    result=fourier_batch(x.to(torch.complex64),norm="backward").real
    return result.to(x.dtype)

#----------------
class layer_abs_positional_embedding(torch.nn.Module):
  def __init__(self, sequence_length,embedding_dim):
    super().__init__()
    self.sequence_length=sequence_length
    self.embedding_dim=embedding_dim
    
    self.embedding=torch.nn.Embedding(
      num_embeddings=self.sequence_length+1,
      embedding_dim=self.embedding_dim,
      padding_idx=0
    )
    self.register_buffer("indices",torch.arange(start=1, end=(self.sequence_length+1), step=1,dtype=torch.long))
    
  def forward(self, x):
    B=x.size(0)
    mask=self.get_mask(x)
    input_seq=torch.unsqueeze(self.indices,dim=0)
    input_seq=input_seq.expand((B,self.sequence_length))
    input_seq=torch.where(
      mask,
      torch.tensor(0,dtype=torch.long,device=input_seq.device),
      input_seq
    )
    embedded_positions_masked=self.embedding(input_seq)
    y=x+embedded_positions_masked
    return y
  
  def get_mask(self,x):
    with torch.no_grad():
      time_sum=torch.sum(x,dim=2)
      condition=(time_sum==0.0)
      mask_final=torch.zeros(condition.size(),dtype=torch.bool,device=x.device)
      mask_final=torch.where(condition,True,mask_final)
    return mask_final.detach()

#layer tf_encoder
class layer_tf_encoder(torch.nn.Module):
    def __init__(self, dense_dim, times, features, pad_value, dropout_rate_1, dropout_rate_2,
                 attention_type="MultiHead", num_heads=2, act_fct="ELU", bias=True,
                 parametrizations="None", normalization_type="LayerNorm", normalization_position="Pre",
                 device=None, dtype=None, residual_type="None"):
        super().__init__()
        
        self.dense_dim = dense_dim
        self.dropout_rate_1 = dropout_rate_1
        self.dropout_rate_2 = dropout_rate_2
        self.features = features
        self.times = times
        self.bias = bias
        self.parametrizations = parametrizations
        self.act_fct_name = act_fct
        self.normalization_type = normalization_type
        self.attention_type = attention_type
        self.num_heads = num_heads
        
        # Flags 
        self.is_pre_norm = (normalization_position == "Pre")
        self.is_fourier = (attention_type == "Fourier")
        
        if isinstance(pad_value, torch.Tensor):
            self.register_buffer("pad_value", pad_value.clone().float())
        else:
            self.register_buffer("pad_value", torch.tensor(pad_value, dtype=torch.float))
       
        # Attention Layer
        if self.attention_type == "MultiHead":
            self.attention = torch.nn.MultiheadAttention(
                embed_dim=self.features,
                num_heads=self.num_heads,
                dropout=0,
                batch_first=True,
                device=device, 
                dtype=dtype
            )
        elif self.attention_type == "Fourier":
            self.attention = layer_fourier_transformation()
        
        #Dropout
        self.dropout_1 = torch.nn.Dropout(p=self.dropout_rate_1)
        self.dropout_2 = torch.nn.Dropout(p=self.dropout_rate_2)
        
        #Normalization
        self.normalization_1 = get_layer_normalization(
            name=self.normalization_type, times=self.times, features=self.features, pad_value=self.pad_value, eps=1e-5
        )
        self.normalization_2 = get_layer_normalization(
            name=self.normalization_type, times=self.times, features=self.features, pad_value=self.pad_value, eps=1e-5
        )

        #Dense
        self.dense_1 = dense_layer_with_mask(
            input_size=self.features, output_size=self.dense_dim, times=self.times, act_fct=self.act_fct_name,
            dropout=0, bias=self.bias, pad_value=self.pad_value, parametrizations=self.parametrizations,
            device=device, dtype=dtype, residual_type="None", normalization_type="None"
        )
        self.dense_2 = dense_layer_with_mask(
            input_size=self.dense_dim, output_size=self.features, times=self.times, act_fct="None",
            dropout=0, bias=self.bias, pad_value=self.pad_value, parametrizations=self.parametrizations,
            device=device, dtype=dtype, residual_type="None", normalization_type="None"
        )
        
        #Residual
        self.residual_connection_1 = layer_residual_connection(residual_type, self.pad_value)
        self.residual_connection_2 = layer_residual_connection(residual_type, self.pad_value)

    def forward(self, x, mask_times):
        mask_features = mask_times.unsqueeze(-1)
        
        #  A: Post-Layer Normalization ---
        if not self.is_pre_norm:
            if self.is_fourier:
                x_input = torch.where(mask_features, 0.0, x)
                y = self.attention(x_input)
            else:
                y = self.attention(query=x, key=x, value=x, key_padding_mask=mask_times)[0]
                
            y = self.dropout_1(y)
            y = torch.where(mask_features, self.pad_value, y)
            y, mask_times = self.residual_connection_1(x=x, y=y, mask_times=mask_times)
            y, mask_times = self.normalization_1(y, mask_times)
      
            proj_output, proj_mask = self.dense_1(y, mask_times)
            proj_output, proj_mask = self.dense_2(proj_output, proj_mask)
            proj_dropout = self.dropout_2(proj_output)
            proj_dropout = torch.where(mask_features, self.pad_value, proj_dropout)
            
            output, mask_times = self.residual_connection_2(x=y, y=proj_dropout, mask_times=mask_times)
            output, mask_times = self.normalization_2(output, mask_times)
        
        #  B: Pre-Layer Normalization ---
        else:
            xn = self.normalization_1(x, mask_times)[0]
            if self.is_fourier:
                xn_input = torch.where(mask_features, 0.0, xn)
                y = self.attention(xn_input)
            else:
                y = self.attention(query=xn, key=xn, value=xn, key_padding_mask=mask_times)[0]
                
            y = self.dropout_1(y)
            y = torch.where(mask_features, self.pad_value, y)
            y, mask_times = self.residual_connection_1(x=x, y=y, mask_times=mask_times)
      
            yn, mask_times = self.normalization_2(y, mask_times) 
            proj_output, proj_mask = self.dense_1(yn, mask_times)
            proj_output, proj_mask = self.dense_2(proj_output, proj_mask)
            proj_dropout = self.dropout_2(proj_output)
            proj_dropout = torch.where(mask_features, self.pad_value, proj_dropout)
            
            output, mask_times = self.residual_connection_2(x=y, y=proj_dropout, mask_times=mask_times)
               
        return output, mask_times

#Merge Leyer
class merge_layer(torch.nn.Module):
  def __init__(self,times,features,n_extracted_features,n_input_streams,pad_value,pooling_type="Max",normalization_type="None",final_normalization_type="RMSNorm",attention_type="MultiHead",num_heads=1,device=None,dtype=None):
    super().__init__()
    
    self.times=times
    self.features=features
    
    if isinstance(pad_value, torch.Tensor):
        #self.pad_value = pad_value.detach().float()
        self.register_buffer("pad_value",pad_value.clone().float())
    else:
        #self.pad_value = torch.tensor(pad_value,dtype=torch.float)
        self.register_buffer("pad_value",torch.tensor(pad_value,dtype=torch.float))
    
    self.pooling_type=pooling_type
    if self.pooling_type=="Max" or self.pooling_type=="MaxTimes":
      self.merge_pooling_type_times="Max"
    elif self.pooling_type=="MinMax" or self.pooling_type=="MinMaxTimes":
      self.merge_pooling_type_times="MinMax"
    elif self.pooling_type=="Min":
      self.merge_pooling_type_times="Min"
    elif self.pooling_type=="AverageTimes":
      self.merge_pooling_type_times="Average"
    elif self.pooling_type=="WeightedAverageTimes":
      self.merge_pooling_type_times="WeightedAverage"   

    self.n_extracted_features=n_extracted_features
    self.n_input_streams=n_input_streams
    self.pooling_type=pooling_type
    self.attention_type=attention_type
    self.num_heads=num_heads
    
    if self.merge_pooling_type_times=="MinMax":
      self.n_pooling_features=2*self.features
    else:
      self.n_pooling_features=self.features
    
    self.normalization_type=normalization_type
    self.norm_layer_list=torch.nn.ModuleList()
    for r in range(self.n_input_streams):
      self.norm_layer_list.append(
        get_layer_normalization(
          name= self.normalization_type,
          times=self.times, 
          features=self.features,
          pad_value=self.pad_value,
          eps=1e-5
          )
        )

    self.pooling_layer=exreme_pooling_over_time(
      times=self.times,
      features=self.features,
      pooling_type=self.merge_pooling_type_times,
      pad_value=self.pad_value
      )
      
    if self.pooling_type == "Max" or self.pooling_type == "Min" or self.pooling_type == "MinMax":  
      self.pooling_over_features=layer_adaptive_extreme_pooling_1d(
        output_size=self.n_extracted_features,
        pooling_type=self.pooling_type
        )
      final_dim=self.n_extracted_features
    else:
      self.pooling_over_features=torch.nn.Identity()
      final_dim=self.n_pooling_features
      
    if self.attention_type=="MultiHead":
      self.attention_layer=torch.nn.MultiheadAttention(
        embed_dim=self.n_pooling_features, 
        num_heads=self.num_heads, 
        dropout=0.0, 
        bias=True, 
        add_bias_kv=False, 
        add_zero_attn=False, 
        kdim=None, 
        vdim=None, 
        batch_first=True, 
        device=device, 
        dtype=dtype)
    elif self.attention_type=="Fourier":
      self.attention_layer=layer_fourier_transformation()
      
    self.act_fct=torch.nn.Softmax(dim=1)
    
    self.dense_weights=torch.nn.Linear(
      in_features=self.n_pooling_features*self.n_input_streams, 
      out_features=self.n_input_streams, 
      bias=True, 
      device=device, 
      dtype=dtype)
      
    self.final_normalization=get_layer_normalization(
        name=final_normalization_type,
        times=1, 
        features=final_dim,
        pad_value=self.pad_value,
        eps=1e-6
      )

  def forward(self,tensor_list,mask_times):
    #Extract features by pooling and conotate to a new sequence
    for r in range(self.n_input_streams):
      tmp_tensor=tensor_list[r]
      tmp_norm_layer=self.norm_layer_list[r]
      extracted=tmp_norm_layer(x=tmp_tensor,mask_times=mask_times)
      extracted=self.pooling_layer(extracted[0],get_FeatureMask_from_mask(extracted[1],extracted[0].size(2)))
      extracted=torch.unsqueeze(extracted,dim=1) #(B,1,F)
      if r==0:
        extracted_seq=extracted
      else:
        extracted_seq=torch.cat((extracted_seq,extracted),dim=1) #(B,n,F) or (B,N,2*F)

    # calculate weights for merging
    if self.attention_type=="MultiHead":
      attn=self.attention_layer(extracted_seq,extracted_seq,extracted_seq)[0]
    elif self.attention_type=="Fourier":
      attn=self.attention_layer(extracted_seq)
    attn=torch.flatten(input=attn, start_dim=1, end_dim=-1)
    weights=self.act_fct(self.dense_weights(attn))
    weights=torch.unsqueeze(weights,dim=1)

    #Calculate finale representation
    final=torch.matmul(input=weights, other=extracted_seq)
    final=torch.squeeze(final,dim=1)
    final=self.pooling_over_features(final)
    final,_=self.final_normalization(final,None)
    return final


#Layer Class Mean
#Calculates the class mean for the given tensor and classes
#Input
# * x Tensor Embeddings of shape (Batch, Features)
# * classes Tensor with class indices starting at 0.
# * total_classes int tensor with the total number of classes.
#returns a tensor of shape (total_classes,Features)
class layer_class_mean(torch.nn.Module):
  def __init__(self):
    super().__init__()

  def forward(self, x, classes, total_classes):
      index_matrix = torch.zeros(
          classes.size(0), 
          total_classes, 
          dtype=x.dtype, 
          device=x.device
      )
      index_matrix.scatter_(1, classes.long().unsqueeze(1), 1.0)
      cases_per_class = torch.sum(index_matrix, dim=0, keepdim=True)
      safe_counts = torch.clamp(cases_per_class, min=1.0)
      inv_cases = torch.reciprocal(safe_counts)
      class_sum = torch.matmul(index_matrix.t(), x)
      class_mean = class_sum * inv_cases.view(-1, 1)
      return class_mean

# Layer layer_protonet_metric
# Calculates the distance of sample to prototypes
# Input
# * x sample of Shape (Batch, Features)
# * prototypes Tensor of shape (num_classes, Features)
#Output Tensor of Shape (Batch, num_classes)
class layer_protonet_metric(torch.nn.Module):
  def __init__(self,metric_type="Euclidean"):
    super().__init__()
    self.alpha=torch.nn.Parameter((torch.ones(1)-1e-8))
    self.metric_type=metric_type
    self.use_euclidean = (metric_type == "Euclidean")
  def forward(self,x,prototypes):
    if self.use_euclidean:
        x_norm = torch.sum(torch.square(x), dim=-1, keepdim=True)          
        proto_norm = torch.sum(torch.square(prototypes), dim=-1, keepdim=True).t() 
        cross_term = 2.0 * torch.matmul(x, prototypes.t())              
        sq_distance = x_norm + proto_norm - cross_term
        distance_matrix = torch.sqrt(torch.clamp(sq_distance, min=1e-8))
    else:
      distance_matrix=CosineDistance(
        x=x,
        y=prototypes,
        eps=1e-8
      )
    return self.get_scaling_factor()*distance_matrix
  def get_scaling_factor(self):
    return torch.sqrt(torch.square(self.alpha+1e-8))


#Turning Layer
class turning_layer(torch.nn.Module):
    def __init__(self, input_size, output_size, times, pad_value, connection_type="Regular", 
                 act_fct="ELU", bias=False, normalization_type="LayerNorm", dropout=0.0, 
                 parametrizations="None", device=None, dtype=None, residual_type="None"):
        super().__init__()
        self.input_size = input_size
        self.features = output_size
        self.bias = bias
        self.times = times
        self.parametrizations = parametrizations
        if isinstance(pad_value, torch.Tensor):
            self.register_buffer("pad_value", pad_value.clone().float())
        else:
            self.register_buffer("pad_value", torch.tensor(pad_value, dtype=torch.float))
        
        if self.bias:
            self.bias_param = torch.nn.Parameter(torch.zeros(1))
        else:
            self.register_buffer('bias_param', torch.zeros(1))
            
        if input_size != output_size:
            self.projection = torch.nn.Linear(
                in_features=input_size, 
                out_features=output_size, 
                bias=False, 
                device=device, 
                dtype=dtype
            )
        else:
            self.projection = torch.nn.Identity()
            
        self.act_fct_name = act_fct
        self.act_fct = get_act_fct(self.act_fct_name, input_dim=self.features, output_dim=self.features)
        
        self.normalization_layer = get_layer_normalization(
            name=normalization_type,
            times=self.times,
            features=self.features,
            pad_value=self.pad_value,
            eps=1e-5
        )
        
        self.weights_cosinus = torch.nn.Parameter(torch.rand((self.features, self.features)))
        self.weights_sinus = torch.nn.Parameter(torch.rand((self.features, self.features)))
        self.weights_alpha = torch.nn.Parameter(torch.rand((self.features, 1)))
        
        if self.parametrizations == "OrthogonalWeights":
            torch.nn.utils.parametrizations.orthogonal(module=self, name='weights_cosinus', orthogonal_map="matrix_exp")
            torch.nn.utils.parametrizations.orthogonal(module=self, name='weights_sinus', orthogonal_map="matrix_exp")
            torch.nn.utils.parametrizations.orthogonal(module=self, name='weights_alpha', orthogonal_map="matrix_exp")
        elif self.parametrizations == "WeightNorm":
            torch.nn.utils.parametrizations.weight_norm(module=self, name='weights_cosinus', dim=0)
            torch.nn.utils.parametrizations.weight_norm(module=self, name='weights_sinus', dim=0)
            torch.nn.utils.parametrizations.weight_norm(module=self, name='weights_alpha', dim=0)
        elif self.parametrizations == "SpectralNorm":
            torch.nn.utils.spectral_norm(module=self, name='weights_cosinus', n_power_iterations=1, eps=1e-12, dim=None)
            torch.nn.utils.spectral_norm(module=self, name='weights_sinus', n_power_iterations=1, eps=1e-12, dim=None)
            torch.nn.utils.spectral_norm(module=self, name='weights_alpha', n_power_iterations=1, eps=1e-12, dim=None)
            
        # Dropout
        if dropout > 0:
            self.dropout = layer_dropout_with_mask(p=dropout, pad_value=self.pad_value)
        else:
            self.dropout = identity_layer(pad_value=self.pad_value, apply_masking=True)
            
        # Residual-Verbindung
        self.residual_connection = layer_residual_connection(residual_type, self.pad_value)    
  
    def forward(self, x, mask_times):
        x_proj = self.projection(x)  # (B, T, F)
        
        alpha = torch.matmul(x_proj, self.weights_alpha) + self.bias_param  # (B, T, 1)
        alpha = self.act_fct(alpha.squeeze(-1)).unsqueeze(-1).unsqueeze(-1)  # (B, T, 1, 1)
        
        turning_matrix = (self.weights_cosinus * torch.cos(alpha)) + (self.weights_sinus * torch.sin(alpha))
        
        #  (B, T, F, F) x (B, T, F, 1) -> (B, T, F, 1) -> (B, T, F)
        y = torch.matmul(turning_matrix, x_proj.unsqueeze(-1)).squeeze(-1)
        
        y, mask_times = self.normalization_layer(y, mask_times)
        y, mask_times = self.dropout(x=y, mask_times=mask_times)
        y, mask_times = self.residual_connection(x=x_proj, y=y, mask_times=mask_times)
        
        return y, mask_times  
   
     
