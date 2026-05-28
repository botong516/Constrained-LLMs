from transformers import TrainerCallback

class OneEpochStopCallback(TrainerCallback):
    def on_epoch_end(self, args, state, control, **kwargs):
        control.should_training_stop = True
        return control
