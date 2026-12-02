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
import types
import json

from .Layers import (
  masking_layer,
  layer_dropout_with_mask,
  exreme_pooling_over_time,
  pairwise_orthogonal_dense,
  dense_layer_with_mask,
  layer_adaptive_extreme_pooling_1d,
  merge_layer,
  layer_class_mean,
  layer_protonet_metric,
  layer_residual_connection
)

from .Stacks import (
  stack_tf_encoder_layer,
  stack_recurrent_layers,
  stack_n_gram_convolution,
  stack_dense_layer
)

from .CLSUtils import(
  save_config,
  write_config_to_json
)

from .Normalizers import (
  get_layer_normalization, 
  identity_layer,
  get_FeatureMask_from_mask,
  get_SeqLen_from_mask
)


class TEClassifierSequential(torch.nn.Module):
  def __init__(self,times, features, cls_pooling_features, pad_value,n_target_levels,inc_cls_head=True,cls_input_normalize="None",skip_connection_type="ResidualGate",cls_type="Regular",cls_pooling_type="MinMax", 
              feat_act_fct="ELU",feat_size=50,feat_bias=True,feat_dropout=0.0,feat_parametrizations="None",feat_normalization_type="LayerNorm",
              ng_conv_act_fct="ELU",ng_conv_n_layers=0,ng_conv_ks_min=2, ng_conv_ks_max=4,ng_conv_dropout=0.1, ng_conv_bias=False, ng_conv_parametrizations="None", ng_conv_residual_type="ResidualGate",ng_conv_normalization_type="LayerNorm",
              dense_act_fct="ELU",dense_n_layers=0,dense_dropout=0.0,dense_bias=False,dense_parametrizations="None", dense_residual_type="ResidualGate",dense_normalization_type="LayerNorm",
              rec_act_fct="Tanh",rec_n_layers=0,rec_type="GRU",rec_bidirectional=False,rec_dropout=0.0,rec_bias=False,rec_parametrizations="None",rec_residual_type="ResidualGate",rec_normalization_type="LayerNorm", 
              tf_act_fct="ELU",tf_dense_dim=50,tf_n_layers=0,tf_dropout_rate_1=0.0,tf_dropout_rate_2=0.0,tf_attention_type="MultiHead",tf_positional_type ="absolute",tf_num_heads=1,tf_bias=False,tf_parametrizations="None",tf_residual_type="ResidualGate",tf_normalization_type="LayerNorm", tf_normalization_position="pre",
              final_normalization_type="RMSNorm",
              device=None, dtype=None):
      super().__init__()
      #Save configuration to dict
      self.config=save_config(locals())
      #static mehthod for saving dict
      self.save_config=types.MethodType(write_config_to_json, self) 
      
      self.inc_cls_head=inc_cls_head
      
      self.cls_pooling_type=cls_pooling_type
      if self.cls_pooling_type=="Max" or self.cls_pooling_type=="MaxTimes":
        self.cls_pooling_type_times="Max"
      elif self.cls_pooling_type=="MinMax" or self.cls_pooling_type=="MinMaxTimes":
        self.cls_pooling_type_times="MinMax"
      elif self.cls_pooling_type=="Min":
        self.cls_pooling_type_times="Min"
      elif self.cls_pooling_type=="AverageTimes":
        self.cls_pooling_type_times="Average"
      elif self.cls_pooling_type=="WeightedAverageTimes":
        self.cls_pooling_type_times="WeightedAverage"        
      
      self.feat_size=feat_size
      self.pad_value=pad_value
      self.masking_layer=masking_layer(
        pad_value=pad_value
      )
      
      self.init_normalizer=get_layer_normalization(
        name=cls_input_normalize,
        times=times, 
        features=features,
        pad_value=pad_value,
        eps=1e-6
      )
      
      self.features_resize_layer=dense_layer_with_mask(
          input_size=features,
          pad_value=pad_value,
          times=times,
          output_size=feat_size,
          act_fct=feat_act_fct,
          dropout=feat_dropout,
          bias=feat_bias,
          parametrizations=feat_parametrizations,
          device=device, 
          dtype=dtype,
          residual_type="None",
          normalization_type=feat_normalization_type,
          identity_mode=(feat_size==features)
      )
      
      if tf_n_layers >0:
        self.stack_tf_encoder_layer=stack_tf_encoder_layer(
          dense_dim=tf_dense_dim,
          n_layers=tf_n_layers,
          times=times, 
          features=feat_size,
          pad_value=pad_value,
          dropout_rate_1=tf_dropout_rate_1,
          dropout_rate_2=tf_dropout_rate_2,
          act_fct=tf_act_fct,
          attention_type=tf_attention_type,
          positional_embedding=tf_positional_type ,
          num_heads=tf_num_heads,
          bias=tf_bias,
          parametrizations=tf_parametrizations,
          normalization_type=tf_normalization_type,
          normalization_position=tf_normalization_position,
          device=device, 
          dtype=dtype,
          residual_type=tf_residual_type
        )
      else:
        self.stack_tf_encoder_layer=identity_layer(pad_value=pad_value,apply_masking=True)
      
      if rec_n_layers>0:
        self.stack_recurrent_layers=stack_recurrent_layers(
          times=times,
          hidden_size=feat_size,
          n_layers=rec_n_layers,
          pad_value=pad_value,
          rec_type=rec_type,
          rec_bidirectional=rec_bidirectional,
          dropout=rec_dropout,
          bias=rec_bias,
          return_sequence=True,
          parametrizations=rec_parametrizations,
          device=device, 
          dtype=dtype,
          residual_type=rec_residual_type,
          normalization_type=rec_normalization_type
        )
      else:
        self.stack_recurrent_layers=identity_layer(pad_value=pad_value,apply_masking=True)
          
      if ng_conv_n_layers>0:
        self.stack_n_gram_convolution=stack_n_gram_convolution(
          ks_min=ng_conv_ks_min,
          ks_max=ng_conv_ks_max,
          times=times,
          act_fct=ng_conv_act_fct,
          features=feat_size,
          pad_value=pad_value,
          n_layers=ng_conv_n_layers,
          bias=ng_conv_bias,
          parametrizations=ng_conv_parametrizations,
          device=device,
          dtype=dtype,
          residual_type=ng_conv_residual_type,
          normalization_type=ng_conv_normalization_type
        )
      else:
        self.stack_n_gram_convolution=identity_layer(pad_value=pad_value,apply_masking=True)
        
      if dense_n_layers>0:
        self.stack_dense_layer=stack_dense_layer(
            times=times,
            hidden_size=feat_size,
            n_layers=dense_n_layers,
            pad_value=pad_value,
            dropout=dense_dropout,
            act_fct=dense_act_fct,
            bias=dense_bias,
            normalization_type=dense_normalization_type,
            parametrizations=dense_parametrizations,
            device=device, 
            dtype=dtype,
            residual_type=dense_residual_type
            )
      else:
        self.stack_dense_layer=identity_layer(pad_value=pad_value,apply_masking=True)
      
        
      self.summarize_layer_time=exreme_pooling_over_time(
          times=times,
          features=feat_size,
          pooling_type=self.cls_pooling_type_times,
          pad_value=pad_value)
      
      if self.cls_pooling_type == "Max" or self.cls_pooling_type == "Min" or self.cls_pooling_type == "MinMax":     
          self.cls_pooling_features=cls_pooling_features
          self.summarize_layer_features=layer_adaptive_extreme_pooling_1d(
            output_size=cls_pooling_features,
            pooling_type=cls_pooling_type
          )
      elif self.cls_pooling_type == "MaxTimes" or self.cls_pooling_type == "AverageTimes" or self.cls_pooling_type == "WeightedAverageTimes":
          self.cls_pooling_features=self.feat_size
          self.summarize_layer_features=torch.nn.Identity()
      elif self.cls_pooling_type == "MinMaxTimes":
          self.cls_pooling_features=2*self.feat_size
          self.summarize_layer_features=torch.nn.Identity()     
      self.residual_connection=layer_residual_connection(skip_connection_type,pad_value)  
      
      self.final_normalization=get_layer_normalization(
        name=final_normalization_type,
        times=1, 
        features=self.cls_pooling_features,
        pad_value=self.pad_value,
        eps=1e-6
      )
      
      if inc_cls_head==True:
        if cls_type=="Regular":
          self.classification_head=torch.nn.Linear(
                in_features=self.cls_pooling_features,
                out_features=n_target_levels)
        elif cls_type=="PairwiseOrthogonal":
          self.classification_head=pairwise_orthogonal_dense(
                input_size=self.cls_pooling_features,
                output_size=n_target_levels,
                bias=True,
                pre_dense=False,
                device=device, 
                dtype=dtype)
        elif cls_type=="PairwiseOrthogonalDense":
          self.classification_head=pairwise_orthogonal_dense(
                input_size=self.cls_pooling_features,
                output_size=n_target_levels,
                bias=True,
                pre_dense=True,
                device=device, 
                dtype=dtype)
            
            

  def forward(self,x,prediction_mode=True):
    y_original,mask_original=self.masking_layer(x)
    y_normalized,mask_normalized=self.init_normalizer(y_original,mask_original)
    y_resized,mask_resized=self.features_resize_layer(y_normalized,mask_normalized)
    # Apply N-gram convolution before transformer encoder (fixing 1.1.7 unbound var)
    y,mask=self.stack_n_gram_convolution(y_resized,mask_resized)
    y,mask=self.stack_tf_encoder_layer(y,mask)
    y,mask=self.stack_recurrent_layers(y,mask)
    y,mask=self.stack_dense_layer(y,mask)
    y_final,mask_final=self.residual_connection(y_resized,y,mask)
    y_st=self.summarize_layer_time(y_final,get_FeatureMask_from_mask(mask_final,y_final.size(2))) #(B,F)
    y_sf=self.summarize_layer_features(y_st) #(B,C)
    y_norm,_=self.final_normalization(y_sf,None) #(B,C)
    if self.inc_cls_head==True:
      y_c=self.classification_head(y_norm)
    else:
      y_c=y_norm
    if prediction_mode==False:
      return y_c
    else:
      return torch.nn.Softmax(dim=1)(y_c)

class TEClassifierParallel(torch.nn.Module):
  def __init__(self,times, features, pad_value,n_target_levels,inc_cls_head=True,cls_input_normalize="None",cls_type="regular", 
              shared_feat_layer=True,feat_act_fct="ELU",feat_size=50,feat_bias=True,feat_dropout=0.0,feat_parametrizations="None",feat_normalization_type="LayerNorm",
              ng_conv_act_fct="ELU",ng_conv_n_layers=0,ng_conv_ks_min=2, ng_conv_ks_max=4,ng_conv_dropout=0.1, ng_conv_bias=False, ng_conv_parametrizations="None", ng_conv_residual_type="ResidualGate",ng_conv_normalization_type="LayerNorm",
              dense_act_fct="ELU",dense_n_layers=0,dense_dropout=0.0,dense_bias=False,dense_parametrizations="None", dense_residual_type="ResidualGate",dense_normalization_type="LayerNorm",
              rec_act_fct="Tanh",rec_n_layers=0,rec_type="GRU",rec_bidirectional=False,rec_dropout=0.0,rec_bias=False,rec_parametrizations="None", rec_residual_type="ResidualGate",rec_normalization_type="LayerNorm",
              tf_act_fct="ELU",tf_dense_dim=50,tf_n_layers=0,tf_dropout_rate_1=0.0,tf_dropout_rate_2=0.0,tf_attention_type="MultiHead",tf_positional_type ="absolute",tf_num_heads=1,tf_bias=False,tf_parametrizations="None",tf_residual_type="ResidualGate",tf_normalization_type="LayerNorm", tf_normalization_position="pre",
              merge_attention_type="MultiHead",merge_num_heads=1,merge_normalization_type="LayerNorm",merge_pooling_type="MinMax",merge_pooling_features=2,
              final_normalization_type="RMSNorm",
              device=None, dtype=None):
      super().__init__()
      #Save configuration to dict
      self.config=save_config(locals())
      #static mehthod for saving dict
      self.save_config=types.MethodType(save_config, self)
      
      self.inc_cls_head=inc_cls_head
      self.shared_feat_layer=shared_feat_layer
      self.n_streams=1
      
      if merge_pooling_type=="MaxTimes" or merge_pooling_type=="MaxTimes" or merge_pooling_type=="AverageTimes" or merge_pooling_type=="WeightedAverageTimes":
        self.merge_pooling_features=feat_size
      elif merge_pooling_type=="MinMaxTimes" or merge_pooling_type=="MinMaxTimes":
        self.merge_pooling_features=2*feat_size
      else:
        self.merge_pooling_features=merge_pooling_features
 
      self.masking_layer=masking_layer(
        pad_value=pad_value
      )
      
      self.init_normalizer=get_layer_normalization(
        name=cls_input_normalize,
        times=times, 
        features=features,
        pad_value=pad_value,
        eps=1e-6
      )
      

      self.features_resize_layer=dense_layer_with_mask(
          input_size=features,
          pad_value=pad_value,
          output_size=feat_size,
          times=times,
          act_fct=feat_act_fct,
          dropout=feat_dropout,
          bias=feat_bias,
          parametrizations=feat_parametrizations,
          device=device, 
          dtype=dtype,
          residual_type="None",
          normalization_type=feat_normalization_type,
          identity_mode=(feat_size==features)
      )

      if tf_n_layers >0:
        self.n_streams+=1
        self.stack_tf_encoder_layer=stack_tf_encoder_layer(
          dense_dim=tf_dense_dim,
          n_layers=tf_n_layers,
          times=times, 
          features=feat_size,
          dropout_rate_1=tf_dropout_rate_1,
          dropout_rate_2=tf_dropout_rate_2,
          act_fct=tf_act_fct,
          attention_type=tf_attention_type,
          positional_embedding=tf_positional_type ,
          num_heads=tf_num_heads,
          bias=tf_bias,
          parametrizations=tf_parametrizations,
          normalization_type=tf_normalization_type,
          normalization_position=tf_normalization_position,
          pad_value=pad_value,
          device=device, 
          dtype=dtype,
          residual_type=tf_residual_type
        )
        if self.shared_feat_layer==False:
          self.features_resize_layer_tf=dense_layer_with_mask(
              input_size=features,
              output_size=feat_size,
              times=times,
              act_fct=tf_act_fct,
              dropout=feat_dropout,
              bias=feat_bias,
              parametrizations=feat_parametrizations,
              pad_value=pad_value,
              device=device, 
              dtype=dtype,
              residual_type="None",
              normalization_type=feat_normalization_type,
              identity_mode=(feat_size==features)
          )        
        else:
          self.features_resize_layer_tf=None
      else:
        self.stack_tf_encoder_layer=None
        self.features_resize_layer_tf=None
      
      if rec_n_layers>0:
        self.n_streams+=1
        self.stack_recurrent_layers=stack_recurrent_layers(
          times=times,
          hidden_size=feat_size,
          n_layers=rec_n_layers,
          rec_type=rec_type,
          rec_bidirectional=rec_bidirectional,
          dropout=rec_dropout,
          bias=rec_bias,
          pad_value=pad_value,
          return_sequence=True,
          parametrizations=rec_parametrizations,
          device=device, 
          dtype=dtype,
          residual_type=rec_residual_type,
          normalization_type=rec_normalization_type
        )
        if self.shared_feat_layer==False:
          self.features_resize_layer_rec=dense_layer_with_mask(
              input_size=features,
              output_size=feat_size,
              times=times,
              act_fct=rec_act_fct,
              dropout=feat_dropout,
              bias=feat_bias,
              parametrizations=feat_parametrizations,
              pad_value=pad_value,
              device=device, 
              dtype=dtype,
              residual_type="None",
              normalization_type=feat_normalization_type,
              identity_mode=(feat_size==features)
          )   
        else:
          self.features_resize_layer_rec=None
      else:
        self.stack_recurrent_layers=None
        self.features_resize_layer_rec=None
          
      if ng_conv_n_layers>0:
        self.n_streams+=1
        self.stack_n_gram_convolution=stack_n_gram_convolution(
          ks_min=ng_conv_ks_min,
          ks_max=ng_conv_ks_max,
          times=times,
          act_fct=ng_conv_act_fct,
          features=feat_size,
          n_layers=ng_conv_n_layers,
          bias=ng_conv_bias,
          parametrizations=ng_conv_parametrizations,
          device=device,
          dtype=dtype,
          pad_value=pad_value,
          dropout=ng_conv_dropout,
          residual_type=ng_conv_residual_type,
          normalization_type=ng_conv_normalization_type
        )

        if self.shared_feat_layer==False:        
          self.features_resize_layer_conv=dense_layer_with_mask(
              input_size=features,
              output_size=feat_size,
              times=times,
              act_fct=ng_conv_act_fct,
              dropout=feat_dropout,
              bias=feat_bias,
              parametrizations=feat_parametrizations,
              device=device, 
              dtype=dtype,
              pad_value=pad_value,
              residual_type="None",
              normalization_type=feat_normalization_type,
              identity_mode=(feat_size==features)
          )        
        else:
          self.features_resize_layer_conv=None
      else:
        self.stack_n_gram_convolution=None
        self.features_resize_layer_conv=None
        
      if dense_n_layers>0:
        self.n_streams+=1
        self.stack_dense_layer=stack_dense_layer(
            times=times,
            hidden_size=feat_size,
            n_layers=dense_n_layers,
            dropout=dense_dropout,
            act_fct=dense_act_fct,
            bias=dense_bias,
            normalization_type=dense_normalization_type,
            parametrizations=dense_parametrizations,
            device=device, 
            pad_value=pad_value,
            dtype=dtype,
            residual_type=dense_residual_type
            )

        if self.shared_feat_layer==False:            
          self.features_resize_layer_dense=dense_layer_with_mask(
              input_size=features,
              output_size=feat_size,
              times=times,
              act_fct=dense_act_fct,
              dropout=feat_dropout,
              bias=feat_bias,
              parametrizations=feat_parametrizations,
              pad_value=pad_value,
              device=device, 
              dtype=dtype,
              residual_type="None",
              normalization_type=feat_normalization_type,
              identity_mode=(feat_size==features)
          )
        else:
          self.features_resize_layer_dense=None
      else:
        self.stack_dense_layer=None
        self.features_resize_layer_dense=None
        
      self.merge_layer=merge_layer(
        times=times,
        features=feat_size,
        n_extracted_features=self.merge_pooling_features,
        n_input_streams=self.n_streams,
        pooling_type=merge_pooling_type,
        normalization_type=merge_normalization_type,
        final_normalization_type=final_normalization_type,
        pad_value=pad_value,
        attention_type=merge_attention_type,
        num_heads=merge_num_heads,
        device=device,
        dtype=dtype
      )
      
      if inc_cls_head==True:
        if cls_type=="Regular":
          self.classification_head=torch.nn.Linear(
                in_features=self.merge_pooling_features,
                out_features=n_target_levels)
        elif cls_type=="PairwiseOrthogonal":
          self.classification_head=pairwise_orthogonal_dense(
                input_size=self.merge_pooling_features,
                output_size=n_target_levels,
                bias=True,
                pre_dense=False,
                device=device, 
                dtype=dtype)
        elif cls_type=="PairwiseOrthogonalDense":
          self.classification_head=pairwise_orthogonal_dense(
                input_size=self.merge_pooling_features,
                output_size=n_target_levels,
                bias=True,
                pre_dense=True,
                device=device, 
                dtype=dtype)
              

  def forward(self,x,prediction_mode=True):
    y,mask=self.masking_layer(x)
    y,mask=self.init_normalizer(y,mask)
    
    y_original,mask_original=self.features_resize_layer(y,mask)
    tensor_list=[y_original.clone()]
    
    if not self.stack_tf_encoder_layer==None:
      if self.shared_feat_layer==False:
        tmp_tf,mask_tf=self.features_resize_layer_tf(y,mask)
      else:
        tmp_tf,mask_tf=self.features_resize_layer(y,mask)
      tmp_tf,mask_tf=self.stack_tf_encoder_layer(tmp_tf,mask_tf)
      tensor_list.append(tmp_tf.clone())
      
    if not self.stack_recurrent_layers==None:
      if self.shared_feat_layer==False:
        tmp_rec,mask_rec=self.features_resize_layer_rec(y,mask)
      else:
        tmp_rec,mask_rec=self.features_resize_layer(y,mask)
      tmp_rec,mask_rec=self.stack_recurrent_layers(tmp_rec,mask_rec)
      tensor_list.append(tmp_rec.clone())
      
    if not self.stack_n_gram_convolution==None:
      if self.shared_feat_layer==False:
        tmp_ng,mask_ng=self.features_resize_layer_conv(y,mask)
      else:
        tmp_ng,mask_ng=self.features_resize_layer(y,mask)
      tmp_ng,mask_ng=self.stack_n_gram_convolution(tmp_ng,mask_ng)
      tensor_list.append(tmp_ng.clone())
      
    if not self.stack_dense_layer==None:
      if self.shared_feat_layer==False:
        tmp_dense,mask_dense=self.features_resize_layer_dense(y,mask)
      else:
        tmp_dense,mask_dense=self.features_resize_layer(y,mask)
      tmp_dense,mask_dense=self.stack_dense_layer(tmp_dense,mask_dense)
      tensor_list.append(tmp_dense.clone())
    
    #Merge  
    result=self.merge_layer(tensor_list,mask_original)
    if self.inc_cls_head==True:
      result=self.classification_head(result)
    if prediction_mode==False:
      return result
    else:
      return torch.nn.Softmax(dim=1)(result)
  

#-------------------------
class TEClassifierReferencePoint(torch.nn.Module):
  def __init__(self,times, features, pad_value,target_levels,core_net_type,skip_connection_type="ResidualGate",cls_n_ref_points=2,embedding_dim=2,inc_cls_head=True,cls_type="regular", cls_input_normalize="None",
              shared_feat_layer=True, feat_act_fct="ELU",feat_size=50,feat_bias=True,feat_dropout=0.0,feat_parametrizations="None",feat_normalization_type="LayerNorm",
              ng_conv_act_fct="ELU",ng_conv_n_layers=0,ng_conv_ks_min=2, ng_conv_ks_max=4,ng_conv_dropout=0.1, ng_conv_bias=False, ng_conv_parametrizations="None", ng_conv_residual_type="ResidualGate",ng_conv_normalization_type="LayerNorm",
              dense_act_fct="ELU",dense_n_layers=0,dense_dropout=0.0,dense_bias=False,dense_parametrizations="None", dense_residual_type="ResidualGate",dense_normalization_type="LayerNorm",
              rec_act_fct="Tanh",rec_n_layers=0,rec_type="GRU",rec_bidirectional=False,rec_dropout=0.0,rec_bias=False,rec_parametrizations="None", rec_residual_type="ResidualGate",rec_normalization_type="LayerNorm",
              tf_act_fct="ELU",tf_dense_dim=50,tf_n_layers=0,tf_dropout_rate_1=0.0,tf_dropout_rate_2=0.0,tf_attention_type="MultiHead",tf_positional_type ="absolute",tf_num_heads=1,tf_bias=False,tf_parametrizations="None",tf_residual_type="ResidualGate",tf_normalization_type="LayerNorm", tf_normalization_position="pre",
              merge_attention_type="MultiHead",merge_num_heads=1,merge_normalization_type="LayerNorm",
              cls_times_pooling_type="MinMax",
              merge_times_pooling_type="MinMax",
              metric_type="Euclidean",
              final_normalization_type="RMSNorm",
              device=None, dtype=None):
    super().__init__()
    #Save configuration to dict
    self.config=save_config(locals())
    #static mehthod for saving dict
    self.save_config=types.MethodType(write_config_to_json, self)    
    #Number of categories/classes
    self.n_target_levels=len(target_levels)
    #Embedding dim
    self.embedding_dim=embedding_dim
    #Metric Type
    self.metric_type=metric_type
    # number ref points
    self.cls_n_ref_points=2
    #Core net
    if core_net_type=="sequential":
      if cls_times_pooling_type=="Max":
        self.cls_pooling_features=self.embedding_dim
        self.cls_times_pooling_type="MaxTimes"
        self.projection_input=feat_size
      elif cls_times_pooling_type=="Average":
        self.cls_pooling_features=self.embedding_dim
        self.cls_times_pooling_type="AverageTimes"  
      elif cls_times_pooling_type=="WeightedAverage":
        self.cls_pooling_features=self.embedding_dim
        self.cls_times_pooling_type="WeightedAverageTimes" 
        
      self.core_net=TEClassifierSequential(
        times=times, 
        features=features, 
        pad_value=pad_value,
        n_target_levels=self.n_target_levels,
        inc_cls_head=False,
        skip_connection_type=skip_connection_type,
        cls_type="regular",
        cls_pooling_type=self.cls_times_pooling_type,
        cls_pooling_features=self.cls_pooling_features,
        cls_input_normalize=cls_input_normalize,
        feat_act_fct=feat_act_fct,
        feat_size=feat_size,
        feat_bias=feat_bias,
        feat_dropout=feat_dropout,
        feat_parametrizations=feat_parametrizations,
        feat_normalization_type=feat_normalization_type,
        ng_conv_act_fct=ng_conv_act_fct,
        ng_conv_n_layers=ng_conv_n_layers,
        ng_conv_ks_min=ng_conv_ks_min, 
        ng_conv_ks_max=ng_conv_ks_max, 
        ng_conv_bias=ng_conv_bias, 
        ng_conv_dropout=ng_conv_dropout,
        ng_conv_residual_type=ng_conv_residual_type,
        ng_conv_parametrizations=ng_conv_parametrizations,
        ng_conv_normalization_type=ng_conv_normalization_type,
        dense_act_fct=dense_act_fct,
        dense_n_layers=dense_n_layers,
        dense_dropout=dense_dropout,
        dense_bias=dense_bias,
        dense_parametrizations=dense_parametrizations,
        dense_residual_type=dense_residual_type,
        dense_normalization_type=dense_normalization_type,
        rec_act_fct=rec_act_fct,
        rec_n_layers=rec_n_layers,
        rec_type=rec_type,
        rec_bidirectional=rec_bidirectional,
        rec_dropout=rec_dropout,
        rec_bias=rec_bias,
        rec_parametrizations=rec_parametrizations,
        rec_residual_type=rec_residual_type,
        rec_normalization_type=rec_normalization_type,
        tf_act_fct=tf_act_fct,
        tf_dense_dim=tf_dense_dim,
        tf_n_layers=tf_n_layers,
        tf_dropout_rate_1=tf_dropout_rate_1,
        tf_dropout_rate_2=tf_dropout_rate_2,
        tf_attention_type=tf_attention_type,
        tf_positional_type =tf_positional_type ,
        tf_num_heads=tf_num_heads,
        tf_bias=tf_bias,
        tf_parametrizations=tf_parametrizations,
        tf_residual_type=tf_residual_type,
        tf_normalization_type=tf_normalization_type,
        tf_normalization_position=tf_normalization_position,
        device=device, 
        dtype=dtype,
        final_normalization_type=final_normalization_type
      )
    elif core_net_type=="parallel":
      if merge_times_pooling_type=="Max":
        self.merge_pooling_features=self.embedding_dim
        self.merge_pooling_type="MaxTimes"
      elif merge_times_pooling_type=="MinMax":
        self.merge_pooling_features=2*self.embedding_dim
        self.merge_pooling_type="MinMaxTimes"
      elif merge_times_pooling_type=="Average":
        self.merge_pooling_features=self.embedding_dim
        self.merge_pooling_type="AverageTimes"  
      elif merge_times_pooling_type=="WeightedAverage":
        self.merge_pooling_features=self.embedding_dim
        self.merge_pooling_type="WeightedAverageTimes" 
      
      self.core_net=TEClassifierParallel(
        times=times, 
        features=features, 
        pad_value=pad_value,
        n_target_levels=self.n_target_levels,
        inc_cls_head=False,
        merge_pooling_type=self.merge_pooling_type,
        merge_pooling_features=self.merge_pooling_features,
        cls_input_normalize=cls_input_normalize,
        shared_feat_layer=shared_feat_layer,
        feat_act_fct=feat_act_fct,
        feat_size=feat_size,
        feat_bias=feat_bias,
        feat_dropout=feat_dropout,
        feat_parametrizations=feat_parametrizations,
        feat_normalization_type=feat_normalization_type,
        ng_conv_act_fct=ng_conv_act_fct,
        ng_conv_n_layers=ng_conv_n_layers,
        ng_conv_ks_min=ng_conv_ks_min, 
        ng_conv_ks_max=ng_conv_ks_max, 
        ng_conv_bias=ng_conv_bias,
        ng_conv_dropout=ng_conv_dropout,
        ng_conv_residual_type=ng_conv_residual_type,
        ng_conv_parametrizations=ng_conv_parametrizations,
        ng_conv_normalization_type=ng_conv_normalization_type,
        dense_act_fct=dense_act_fct,
        dense_n_layers=dense_n_layers,
        dense_dropout=dense_dropout,
        dense_bias=dense_bias,
        dense_parametrizations=dense_parametrizations,
        dense_residual_type=dense_residual_type,
        dense_normalization_type=dense_normalization_type,
        rec_act_fct=rec_act_fct,
        rec_n_layers=rec_n_layers,
        rec_type=rec_type,
        rec_bidirectional=rec_bidirectional,
        rec_dropout=rec_dropout,
        rec_bias=rec_bias,
        rec_parametrizations=rec_parametrizations,
        rec_residual_type=rec_residual_type,
        rec_normalization_type=rec_normalization_type,
        tf_act_fct=tf_act_fct,
        tf_dense_dim=tf_dense_dim,
        tf_n_layers=tf_n_layers,
        tf_dropout_rate_1=tf_dropout_rate_1,
        tf_dropout_rate_2=tf_dropout_rate_2,
        tf_attention_type=tf_attention_type,
        tf_positional_type =tf_positional_type ,
        tf_num_heads=tf_num_heads,
        tf_bias=tf_bias,
        tf_parametrizations=tf_parametrizations,
        tf_residual_type=tf_residual_type,
        tf_normalization_type=tf_normalization_type,
        tf_normalization_position=tf_normalization_position,
        device=device, 
        dtype=dtype,
        merge_attention_type=merge_attention_type,
        merge_num_heads=merge_num_heads,
        merge_normalization_type=merge_normalization_type,
        final_normalization_type=final_normalization_type,
      )
    #Layer for the projection
    self.projection_layer=torch.nn.Linear(
        in_features=feat_size,
        out_features=self.embedding_dim,
        bias=False
    )
    self.distance_layer = layer_protonet_metric(metric_type=self.metric_type)
    #Prob Builder
    self.softmax_temp = torch.nn.parameter.Parameter((torch.ones(1)))
    self.prob_builder_act=torch.nn.Softmax(dim=1)
    #Reference Points
    self.ref_points=torch.nn.Embedding(
      num_embeddings=self.cls_n_ref_points, 
      embedding_dim=self.embedding_dim, 
      padding_idx=None, 
      max_norm=None, 
      norm_type=2.0, 
      scale_grad_by_freq=False, 
      sparse=False
    )
    torch.nn.init.orthogonal_(self.ref_points.weight)
    self.logit_builder=torch.nn.Linear(
        in_features=self.cls_n_ref_points,
        out_features=self.n_target_levels,
        bias=True
    )
    
    #ref_pointidx
    self.ref_point_idx=torch.nn.parameter.Buffer(torch.arange(start=0,end=self.cls_n_ref_points))
  def get_ref_points(self):
    idx=torch.unsqueeze(self.ref_point_idx,dim=0)
    points = self.ref_points(idx)
    points = torch.squeeze(points,dim=0)
    return points
  def temperature(self):
    return self.softmax_temp**2 + 1e-4
  def forward(self,x,prediction_mode=True):
    embeddings=self.core_net(x) #(B,F)
    embeddings=self.projection_layer(embeddings)
    ref_points=self.get_ref_points()
    distances=self.distance_layer(
      x=embeddings,
      prototypes=ref_points
    )
    distances_scaled = - distances / (2 * self.temperature())
    logits=self.logit_builder(distances_scaled)
    if prediction_mode==False:
      return logits
    else:
      return self.prob_builder_act(logits)
  
 
###################

class TEClassifierPrototype(torch.nn.Module):
  def __init__(self,times, features, pad_value,target_levels,core_net_type,cls_input_normalize="None",projection_type="Regular",embedding_dim=2,skip_connection_type="ResidualGate",inc_cls_head=True,cls_type="regular", 
              shared_feat_layer=True, feat_act_fct="ELU",feat_size=50,feat_bias=True,feat_dropout=0.0,feat_parametrizations="None",feat_normalization_type="LayerNorm",
              ng_conv_act_fct="ELU",ng_conv_n_layers=0,ng_conv_ks_min=2, ng_conv_ks_max=4,ng_conv_dropout=0.1, ng_conv_bias=False, ng_conv_parametrizations="None", ng_conv_residual_type="ResidualGate",ng_conv_normalization_type="LayerNorm",
              dense_act_fct="ELU",dense_n_layers=0,dense_dropout=0.0,dense_bias=False,dense_parametrizations="None", dense_residual_type="ResidualGate",dense_normalization_type="LayerNorm",
              rec_act_fct="Tanh",rec_n_layers=0,rec_type="GRU",rec_bidirectional=False,rec_dropout=0.0,rec_bias=False,rec_parametrizations="None", rec_residual_type="ResidualGate",rec_normalization_type="LayerNorm",
              tf_act_fct="ELU",tf_dense_dim=50,tf_n_layers=0,tf_dropout_rate_1=0.0,tf_dropout_rate_2=0.0,tf_attention_type="MultiHead",tf_positional_type ="absolute",tf_num_heads=1,tf_bias=False,tf_parametrizations="None",tf_residual_type="ResidualGate",tf_normalization_type="LayerNorm", tf_normalization_position="pre",
              merge_attention_type="MultiHead",merge_num_heads=1,merge_normalization_type="LayerNorm",merge_pooling_features=2,merge_pooling_type="MinMax",
              cls_pooling_features=2,cls_pooling_type="MinMax",
              metric_type="Euclidean",
              final_normalization_type="RMSNorm",
              device=None, dtype=None):
    super().__init__()
    #Save configuration to dict
    self.config=save_config(locals())
    #static mehthod for saving dict
    self.save_config=types.MethodType(write_config_to_json, self) 

    n_target_levels=len(target_levels)

    if core_net_type=="sequential":
      if cls_pooling_type=="MaxTimes":
        self.cls_pooling_features=feat_size
      elif cls_pooling_type=="MinMaxTimes":
        self.cls_pooling_features=2*feat_size
      elif cls_pooling_type=="AverageTimes":
        self.cls_pooling_features=feat_size
      elif cls_pooling_type=="WeightedAverageTimes":
        self.cls_pooling_features=feat_size
      else:
        self.cls_pooling_features=cls_pooling_features

      self.core_net=TEClassifierSequential(
        times=times, 
        features=features, 
        pad_value=pad_value,
        n_target_levels=n_target_levels,
        inc_cls_head=False,
        skip_connection_type=skip_connection_type,
        cls_type="regular",
        cls_pooling_type=cls_pooling_type,
        cls_pooling_features=self.cls_pooling_features, 
        cls_input_normalize=cls_input_normalize,
        feat_act_fct=feat_act_fct,
        feat_size=feat_size,
        feat_bias=feat_bias,
        feat_dropout=feat_dropout,
        feat_parametrizations=feat_parametrizations,
        feat_normalization_type=feat_normalization_type,
        ng_conv_act_fct=ng_conv_act_fct,
        ng_conv_n_layers=ng_conv_n_layers,
        ng_conv_ks_min=ng_conv_ks_min, 
        ng_conv_ks_max=ng_conv_ks_max, 
        ng_conv_bias=ng_conv_bias, 
        ng_conv_dropout=ng_conv_dropout,
        ng_conv_residual_type=ng_conv_residual_type,
        ng_conv_parametrizations=ng_conv_parametrizations,
        ng_conv_normalization_type=ng_conv_normalization_type,
        dense_act_fct=dense_act_fct,
        dense_n_layers=dense_n_layers,
        dense_dropout=dense_dropout,
        dense_bias=dense_bias,
        dense_parametrizations=dense_parametrizations,
        dense_residual_type=dense_residual_type,
        dense_normalization_type=dense_normalization_type,
        rec_act_fct=rec_act_fct,
        rec_n_layers=rec_n_layers,
        rec_type=rec_type,
        rec_bidirectional=rec_bidirectional,
        rec_dropout=rec_dropout,
        rec_bias=rec_bias,
        rec_parametrizations=rec_parametrizations,
        rec_residual_type=rec_residual_type,
        rec_normalization_type=rec_normalization_type,
        tf_act_fct=tf_act_fct,
        tf_dense_dim=tf_dense_dim,
        tf_n_layers=tf_n_layers,
        tf_dropout_rate_1=tf_dropout_rate_1,
        tf_dropout_rate_2=tf_dropout_rate_2,
        tf_attention_type=tf_attention_type,
        tf_positional_type =tf_positional_type ,
        tf_num_heads=tf_num_heads,
        tf_bias=tf_bias,
        tf_parametrizations=tf_parametrizations,
        tf_residual_type=tf_residual_type,
        tf_normalization_type=tf_normalization_type,
        tf_normalization_position=tf_normalization_position,
        device=device, 
        dtype=dtype,
        final_normalization_type=final_normalization_type
      )
    elif core_net_type=="parallel":
      if merge_pooling_type=="MaxTimes":
        self.merge_pooling_features=feat_size
      elif merge_pooling_type=="MinMaxTimes":
        self.merge_pooling_features=2*feat_size
      elif merge_pooling_type=="AverageTimes":
        self.merge_pooling_features=feat_size
      elif merge_pooling_type=="WeightedAverageTimes":
        self.merge_pooling_features=feat_size  
      else:
        self.merge_pooling_features=merge_pooling_features
        
      self.core_net=TEClassifierParallel(
        times=times, 
        features=features, 
        pad_value=pad_value,
        n_target_levels=n_target_levels,
        inc_cls_head=False,
        merge_pooling_type=merge_pooling_type,
        merge_pooling_features=merge_pooling_features,
        cls_input_normalize=cls_input_normalize,
        shared_feat_layer=shared_feat_layer,
        feat_act_fct=feat_act_fct,
        feat_size=feat_size,
        feat_bias=feat_bias,
        feat_dropout=feat_dropout,
        feat_parametrizations=feat_parametrizations,
        feat_normalization_type=feat_normalization_type,
        ng_conv_act_fct=ng_conv_act_fct,
        ng_conv_n_layers=ng_conv_n_layers,
        ng_conv_ks_min=ng_conv_ks_min, 
        ng_conv_ks_max=ng_conv_ks_max, 
        ng_conv_bias=ng_conv_bias,
        ng_conv_dropout=ng_conv_dropout,
        ng_conv_residual_type=ng_conv_residual_type,
        ng_conv_parametrizations=ng_conv_parametrizations,
        ng_conv_normalization_type=ng_conv_normalization_type,
        dense_act_fct=dense_act_fct,
        dense_n_layers=dense_n_layers,
        dense_dropout=dense_dropout,
        dense_bias=dense_bias,
        dense_parametrizations=dense_parametrizations,
        dense_residual_type=dense_residual_type,
        dense_normalization_type=dense_normalization_type,
        rec_act_fct=rec_act_fct,
        rec_n_layers=rec_n_layers,
        rec_type=rec_type,
        rec_bidirectional=rec_bidirectional,
        rec_dropout=rec_dropout,
        rec_bias=rec_bias,
        rec_parametrizations=rec_parametrizations,
        rec_residual_type=rec_residual_type,
        rec_normalization_type=rec_normalization_type,
        tf_act_fct=tf_act_fct,
        tf_dense_dim=tf_dense_dim,
        tf_n_layers=tf_n_layers,
        tf_dropout_rate_1=tf_dropout_rate_1,
        tf_dropout_rate_2=tf_dropout_rate_2,
        tf_attention_type=tf_attention_type,
        tf_positional_type =tf_positional_type ,
        tf_num_heads=tf_num_heads,
        tf_bias=tf_bias,
        tf_parametrizations=tf_parametrizations,
        tf_residual_type=tf_residual_type,
        tf_normalization_type=tf_normalization_type,
        tf_normalization_position=tf_normalization_position,
        device=device, 
        dtype=dtype,
        merge_attention_type=merge_attention_type,
        merge_num_heads=merge_num_heads,
        merge_normalization_type=merge_normalization_type,
        final_normalization_type=final_normalization_type
      )
      
    self.embedding_dim=embedding_dim
    self.classes=torch.from_numpy(np.copy(target_levels))
    self.n_classes=n_target_levels

    self.register_buffer("trained_prototypes",torch.rand((self.n_classes,self.embedding_dim)))
    self.register_buffer("class_labels",torch.arange(end=self.n_classes))
    
    self.projection_type=projection_type
    
    if self.projection_type=="Regular":
      if core_net_type=="sequential":
        self.embedding_head=torch.nn.Linear(
          in_features=self.cls_pooling_features,
          out_features=self.embedding_dim,
          bias=True)
      elif core_net_type=="parallel":
        self.embedding_head=torch.nn.Linear(
          in_features=self.merge_pooling_features,
          out_features=self.embedding_dim,
          bias=True)
    elif self.projection_type=="PairwiseOrthogonal":
      if core_net_type=="sequential":
        self.embedding_head=pairwise_orthogonal_dense(
          input_size=self.cls_pooling_features,
          output_size=self.embedding_dim,
          pre_dense=False,
          bias=True)
      elif core_net_type=="parallel":
        self.embedding_head=pairwise_orthogonal_dense(
          input_size=self.merge_pooling_features,
          output_size=self.embedding_dim,
          pre_dense=False,
          bias=True)
    elif self.projection_type=="PairwiseOrthogonalDense":
      if core_net_type=="sequential":
        self.embedding_head=pairwise_orthogonal_dense(
          input_size=self.cls_pooling_features,
          output_size=self.embedding_dim,
          pre_dense=True,
          bias=True)
      elif core_net_type=="parallel":
        self.embedding_head=pairwise_orthogonal_dense(
          input_size=self.merge_pooling_features,
          output_size=self.embedding_dim,
          pre_dense=True,
          bias=True)          
    
    self.class_mean=layer_class_mean()
    self.metric=layer_protonet_metric(metric_type=metric_type)
    
  def forward(self, input_q,classes_q=None,input_s=None,classes_s=None,class_labels=None, prediction_mode=True):
    if self.training:
      n_classes=class_labels.size()[0]
      #Recode class labels in order to start at 0 for sample and query
      sample_classes=self.recode_classes(classes_s,class_labels).detach()
      query_classes=self.recode_classes(classes_q,class_labels).detach()
      #Calculate Embeddings
      input_all=torch.cat((input_q,input_s),dim=0)
      embeddings_all=self.embed(input_all)
      embeddings_q,embeddings_s=torch.split(embeddings_all,(input_q.size(0),input_s.size(0)),dim=0)
      #Calculate Prototypes      
      prototypes=self.calc_prototypes(input_s=embeddings_s,classes=sample_classes,total_classes=n_classes)
      #Calc distance from query embeddings to global prototypes
      distances=self.metric(x=embeddings_q,prototypes=prototypes)
      logits=torch.exp(-distances)
      return logits, distances, query_classes, embeddings_q, prototypes
    else:
      if input_s is None or (classes_s is None and class_labels is None):
        prototypes=self.trained_prototypes
        class_labels=self.class_labels
      else:
        if class_labels is None:
          class_labels=torch.unique(classes_s,sorted=True)
        sample_classes=self.recode_classes(classes_s,class_labels).detach()
        n_classes=class_labels.size()[0]
        embeddings_s=self.embed(input_s)
        prototypes=self.calc_prototypes(input_s=embeddings_s,classes=sample_classes,total_classes=n_classes)
      embeddings_q=self.embed(input_q)
      distances=self.metric(x=embeddings_q,prototypes=prototypes)
      logits=torch.exp(-distances)
      if prediction_mode==False:
        if classes_q is not None:
          query_classes=self.recode_classes(classes_q,class_labels)
        else: 
          query_classes=None
        return logits, distances, query_classes, embeddings_q, prototypes
      else:
        probabilities=torch.nn.functional.softmax(logits,dim=1)
        return probabilities
    
  def predict_with_samples(self,input_q,input_s,classes_s):
    class_labels=torch.unique(classes_s,sorted=True)
    n_classes=class_labels.size()[0]
    #Recode class labels in order to start at 0 for sample and query
    sample_classes=self.recode_classes(classes_s,class_labels)
    #Calculate mebddings
    input_all=torch.cat((input_q,input_s),dim=0)
    embeddings_all=self.embed(input_all)
    embeddings_q,embeddings_s=torch.split(embeddings_all,(input_q.size(0),input_s.size(0)),dim=0)
    #Calculate Prototypes      
    prototypes=self.calc_prototypes(input_s=embeddings_s,classes=sample_classes,total_classes=n_classes)    
    distances=self.metric(x=embeddings_q,prototypes=prototypes)
    logits=torch.exp(-distances)
    probabilities=torch.nn.functional.softmax(logits,dim=1)
    return probabilities
    
  def recode_classes(self,class_vector,class_labels):
    matches = (class_vector.unsqueeze(0) == class_labels.unsqueeze(1))
    indices = torch.arange(class_labels.size(0), device=class_vector.device).unsqueeze(1)
    class_ids_new=(matches * indices).sum(dim=0)
    return class_ids_new.detach()    
  
  def get_distances(self,inputs,prototypes):
    distances=self.metric(x=self.embed(inputs),prototypes=prototypes)
    return distances
  
  def embed(self, inputs):
    embeddings=self.core_net(inputs)
    embeddings=self.embedding_head(embeddings)
    return embeddings
    
  def get_metric_scale_factor(self):
    return self.metric.get_scaling_factor()
  
  def calc_prototypes(self,input_s,classes,total_classes):
    prototypes=self.class_mean(x=input_s,classes=classes,total_classes=total_classes)
    return prototypes
  
  def set_trained_prototypes(self,prototypes,class_lables):
    self.trained_prototypes.copy_(prototypes)
    self.class_labels.copy_(class_lables)
    
  def get_trained_prototypes(self):
    return self.trained_prototypes
  
  def get_trained_class_labels(self):
    return self.class_labels
  
  def get_embedding_dim(self):
    return self.embedding_dim
