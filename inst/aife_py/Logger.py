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

import csv
import time
import datetime

def _write_dict(file,
                vt, tt, mt,
                vm, tm, mm,
                vb, tb, mb):
  f = open(file, "w", newline = "")
  fieldnames = ["value", "total", "message"]
  writer = csv.DictWriter(f, fieldnames = fieldnames, dialect = 'unix')
  writer.writeheader()
  row = lambda v, t, m : { 'value': v, 'total': t, 'message': m }
  writer.writerow(row(v = vt, t = tt, m = mt))
  writer.writerow(row(v = vm, t = tm, m = mm))
  writer.writerow(row(v = vb, t = tb, m = mb))
  f.close()

def _write_history(file, history):
  f = open(file, "w", newline = "")
  writer = csv.writer(f, dialect = 'unix')
  writer.writerows(history)
  f.close()

def _write(write_fn, args_fn,
           last_log, write_interval):

  if args_fn["file"] == None:
    return None

  log_time = None
  diff = float("inf") if last_log == None else time.time() - last_log

  if diff > write_interval:
    try:
      write_fn(**args_fn)
      log_time = time.time()
    except:
      log_time = last_log

  return log_time

def write_log_py(log_file,
                 value_top = 0, total_top = 1, message_top = "NA",
                 value_middle = 0, total_middle = 1, message_middle = "NA",
                 value_bottom = 0, total_bottom = 1, message_bottom = "NA",
                 last_log = None, write_interval = 2):

  args_fn = { "file": log_file,
              "vt": value_top, "tt": total_top, "mt": message_top,
              "vm": value_middle, "tm": total_middle, "mm": message_middle,
              "vb": value_bottom, "tb": total_bottom, "mb": message_bottom }

  return _write(_write_dict, args_fn, last_log, write_interval)

def write_log_performance_py(log_file, history,
                             last_log = None, write_interval = 2):

  args_fn = { "file": log_file, "history": history }

  return _write(_write_history, args_fn, last_log, write_interval)


class LogWriter:
  def __init__(self,log_file,log_file_loss ,value_top = 1, value_middle = 1, value_bottom = 1,
                  total_top = 2, total_middle = 2, total_bottom = 2, message_top = "Top", message_middle = "Middle",
                  message_bottom = "Bottom", last_log = None, write_interval = 2):
    self.log_file=log_file
    self.log_file_loss=log_file_loss
    self.value_top=value_top
    self.value_middle=value_middle
    self.value_bottom=value_bottom
    self.total_top=total_top
    self.total_middle=total_middle
    self.total_bottom=total_bottom
    self.message_top=message_top
    self.message_middle=message_middle
    self.message_bottom=message_bottom
    self.last_log=last_log
    self.last_log_loss=last_log
    self.write_interval=write_interval
  def set_value(self,value,level):
    if level=="top":
      self.value_top=value
    elif level=="middle":
      self.value_middle=value
    elif level=="bottom":
      self.value_bottom=value
  def inc_value(self,level):
    if level=="top":
      self.value_top+=1
    elif level=="middle":
      self.value_middle+=1
    elif level=="bottom":
      self.value_bottom+=1
  def reset_value(self,level):
    if level=="top":
      self.value_top=0
    elif level=="middle":
      self.value_middle=0
    elif level=="bottom":
      self.value_bottom=0
  def set_history_loss(self,history_loss):
    self.history_loss=history_loss
  def write_log(self):
    if not (self.log_file is None):
      self.last_log=write_log_py(log_file=self.log_file, value_top = self.value_top, value_middle = self.value_middle, value_bottom = self.value_bottom,
                    total_top = self.total_top, total_middle = self.total_middle, total_bottom = self.total_bottom, message_top = self.message_top, message_middle = self.message_middle,
                    message_bottom = self.message_bottom, last_log = self.last_log, write_interval = self.write_interval)
  def write_history_log(self,history_loss):
    if not (self.log_file is None):
      self.last_log_loss=write_log_performance_py(log_file=self.log_file_loss, history=history_loss.tolist(), last_log = self.last_log_loss, write_interval = self.write_interval)

class ProgressLogger:
  def set_start_time(self):
    self.start_time=datetime.datetime.now()
    self.last_point=0.0
  def print_progress(self,trace,epoch,epochs):
      if trace:
        if epoch<=0:
          last_point=self.start_time
        else:
          last_point=self.last_point
        current_point=datetime.datetime.now()
        running_time=(current_point-last_point)
        self.last_point=current_point
        
        rt=(epochs-epoch)*running_time
        rt=rt.seconds
        hours = rt // 3600
        minutes = (rt - (hours * 3600)) // 60
        seconds = rt - (minutes * 60)- (hours * 3600)
        remaining_time='{:04}::{:02}::{:02}'.format(int(hours), int(minutes), int(seconds))

        if (epoch+1)==epochs:
          end_string="\n"
        else:
          end_string="\r"
        print("{:.4f} % | ETA {}".format(
            (epoch+1)/epochs,
            remaining_time
            ),
          end=end_string
        )

  def print_epoch_results(self,trace,loss_only,metric_storage,epoch,epochs,total_steps,metric_criterion,best_metric,best_loss,elc):
    if trace:
      running_time=(datetime.datetime.now()-self.start_time)
      rt=(epochs-epoch)*running_time/(epoch+1)
      rt=rt.seconds
      hours = rt // 3600
      minutes = (rt - (hours * 3600)) // 60
      seconds = rt - (minutes * 60)- (hours * 3600)
      remaining_time='{:04}::{:02}::{:02}'.format(int(hours), int(minutes), int(seconds))

      if (epoch+1)==epochs:
        end_string="\n"
      else:
        end_string="\r"
      if loss_only:
        loss=metric_storage["loss"]
        train_loss=loss[0,epoch]
        val_loss=loss[1,epoch]
        print("{0:6.4f} % | Steps: {1} | Train Loss {2:12.8f} | Val Loss {3:12.8f} Best {4:12.8f} | ELC: {5} | ETA {6}".format(
              (epoch+1)/epochs,
              total_steps,
              train_loss,
              val_loss,
              best_loss,
              elc,
              remaining_time
              ),
            end=end_string
        )
      else:
        metric=metric_storage[metric_criterion]
        train_metric=metric[0,epoch]
        val_metric=metric[1,epoch]
        loss=metric_storage["loss"]
        train_loss=loss[0,epoch]
        val_loss=loss[1,epoch]
        print("{0:6.4f} % | Steps: {1} | Train Loss {2:10.6f} {3} {4:.3f} | Val Loss {5:10.6f} Best {6:10.6f} {7} {8:7.3f} Best {9:7.3f} | ELC: {10} | ETA {11}".format(
              (epoch+1)/epochs,
              total_steps,
              train_loss,
              metric_criterion,
              train_metric,
              val_loss,
              best_loss,
              metric_criterion,
              val_metric,
              best_metric,
              elc,
              remaining_time
              ),
            end=end_string
        )
  def print_final_performance(self,trace,metric_storage,elc):
    if trace:
      if metric_storage["loss"].shape[0]==3:
        index=2
        dataset_type="Test"
      else:
        index=1
        dataset_type="Validation"
      loss=metric_storage["loss"][index,elc-1]
      acc=metric_storage["accuracy"][index,elc-1]
      bacc=metric_storage["balanced_accuracy"][index,elc-1]
      avg_iota=metric_storage["avg_iota"][index,elc-1]
      s_avg_iota=metric_storage["s_avg_iota"][index,elc-1]
      print("Data Set Type: {0} | ELC: {1} | Loss {2:8.4f} | ACC: {3:8.4f} | BACC: {4:8.4f} | Avg. Iota: {5:8.4f} | Smoothed Avg. Iota: {6:8.4f}".format(
        dataset_type,
        elc,
        loss,
        acc,
        bacc,
        avg_iota,
        s_avg_iota
        )
      )
