# config_v6.py - Configuration file using Pydantic

from pydantic import BaseModel, Field, field_validator
from typing import List, Optional, Literal, Union
import json
import os
from pathlib import Path

class TLEDataConfig(BaseModel):
    load_tle_data: bool = Field(default=True, description="Load and work on TLE or skip to dtaloaders")
    raw_tle_directory:str = Field(default="raw_tle_download", description="The folder path for the TLE data, relative to current folder")
    tle_extension:str = Field(default="parquet", description="Type of file the TLE is saved as")
    tle_prefix:str = Field(default="tle", description="Prefix for al the TLE files to be loaded")
    tle_start_index : int = Field(default=0, description="From which index file to load, -1 count from the end of the files")
    num_of_files_to_load : int = Field(default=-1, description="how many files to load, if (-1) load all possible files for start index")
    use_preffered_sat:bool = Field(default=False, description="Use satellites that aare in teh preferred satellites list")

class ModelConfig(BaseModel):
    """Configuration for the satellite prediction model"""
    model_name: str = Field(default="v6_02", description="Name of the model")
    input_features: List[str] = Field(
        default=[
            'EPOCH_NORMALIZED', 'ECCENTRICITY', 'MEAN_MOTION',
            'INCLINATION_SIN', 'INCLINATION_COS', 'RA_OF_ASC_NODE_SIN',
            'RA_OF_ASC_NODE_COS', 'ARG_OF_PERICENTER_SIN', 'ARG_OF_PERICENTER_COS',
            'MEAN_ANOMALY'
        ],
        description="Input features for the model"
    )
    target_time: List[str] = Field(default=['TARGET_TIME_NORMALIZED'], description="Field for the perdiction time vector")
    output_features: List[str] = Field(default=['X', 'Y', 'Z'], description="Output features from the model")
    extra_featurs: List[str] = Field(default=['SAT KEY', 'EPOCH', 'X', 'Y', 'Z'], description="Output features from the model")
    hidden_dim: int = Field(default=128, description="Hidden dimension of the model")
    num_layers: int = Field(default=2, description="Number of layers in the model")
    dropout: float = Field(default=0.1, description="Dropout rate")
    sequence_length: int = Field(default=10, description="Sequence length for the model input")
    learning_rate: float = Field(default=5e-4, description="Learning rate for the model")
    num_heads: int = Field(default=16, description="Number of attention heads")
    num_transformer_layers: int = Field(default=6, description="Number of transformer layers")
    transformer_dropout: float = Field(default=0.1, description="Dropout for transformer layers")
    lstm_dropout: float = Field(default=0.2, description="Dropout for LSTM layers")
    head_dropout: float = Field(default=0.1, description="Dropout for the prediction head")
    weight_decay: float = Field(default=1e-4, description="Weight decay for the optimizer")
    adam_betas: tuple[float, float] = Field(default=(0.9, 0.999), description="Adam optimizer betas")
    adam_eps: float = Field(default=1e-8, description="Adam optimizer epsilon")
    scheduler_T_0: int = Field(default=10, description="Cosine annealing scheduler T_0")
    scheduler_T_mult: int = Field(default=2, description="Cosine annealing scheduler T_mult")
    scheduler_eta_min: float = Field(default=1e-6, description="Cosine annealing scheduler eta_min")
    scheduler_warmup_steps: int = Field(default=1000, description="Number of warmup steps for the learning rate scheduler. Should be ~ (num_train_samples / batch_size) * num_warmup_epochs.")

    # GRU model specific
    gru_hidden_dim: int = Field(default=256, description="Hidden dimension for the GRU layers")
    gru_num_layers: int = Field(default=3, description="Number of layers in the GRU")
    attention_dim: int = Field(default=128, description="Dimension of the attention layer")
    mha_num_heads: int = Field(default=16, description="Multi head attention size for attention only")
    attention_dropout: float = Field(default=0.1, description="Multi head attention dropout")

    # Transformer model specific
    transformer_d_model: int = Field(default=512, description="The input and output dimension of the transformer encoder layers")
    transformer_nhead: int = Field(default=8, description="The number of heads in the multi-head attention mechanism")
    transformer_num_encoder_layers: int = Field(default=6, description="The number of sub-encoder-layers in the transformer encoder")
    transformer_dim_feedforward: int = Field(default=2048, description="The dimension of the feedforward network model in the transformer encoder")

    # V6_06 Features
    fourier_n_features: int = Field(default=128, description="Number of Fourier features for time embedding")
    fourier_scale: float = Field(default=10.0, description="Scale factor for Fourier features")
    se_reduction_ratio: int = Field(default=16, description="Reduction ratio for Squeeze-and-Excitation blocks")

class DataConfig(BaseModel):
    """Configuration for data loading and processing"""
    data_path: str = Field(default="./generated_data", description="Path to the generated data")
    dataset_prefix : str = Field(default="dataset", description="the dataset prefix")
    dataset_name : str = Field(default="dataset", description="the dataset name without the suffix")
    batch_size: int = Field(default=32, description="Batch size for data loaders")
    num_workers: int = Field(default=4, description="Number of workers for data loaders")
    split_strategy: Literal["satellite_group", "row_random"] = Field(
        default="satellite_group",
        description="Hold out whole NORAD IDs, or reproduce the historical random row split",
    )
    train_split: float = Field(default=0.8, description="Training data split ratio")
    val_split: float = Field(default=0.1, description="Validation data split ratio")
    test_split: float = Field(default=0.1, description="Test data split ratio")
    min_num_of_tle_in_a_day:int = Field(default=1, ge=1, description="The required minumum TLEs per day in the model input, integer value")
    requiered_tle_per_day:int = Field(default=0, description="If non 0, require the satellite to have at least this number of TLEs in every24 hours, this value is afffected by the tle_miss_grace_time value")
    max_prediction_days:int = Field(default=1, ge=1, le=100, description="Maximum number of days to predict")
    predict_to_last_tle:bool = Field(default=False, description="In prediction range, if using Real TLE as target, predict to last TLE in range")
    horizon_from_last_input: bool = Field(
        default=False,
        description="Measure the forecast lead from the last input TLE and use real targets in (day - 1, day].",
    )
    tle_miss_grace_time : float = Field(default=0.1, description="How much A TLE sample can miss the expected TLE checkpoint as percentage of the time")
    fill_mising_tles: bool = Field(default=True, description="Fill the mising TLE in sequences through interpulation")
    predict_to_real_tle:bool = Field(default=False, description="When predicting positions, predict to a tarrget TLE")
    num_of_samples: int = Field(default=50000, description="Total test samples to create from TLE data")
    exaustive_generation:int = Field(default=False, description="When exaustive generation, build test set with all possible TLEs, predicting only the target time")
    include_low_smaple_sat:bool = Field(default=False, description="When filtering satellites for sequence length,if False override the <fill_mising_tle> variable, and filter only satellites with high number of samples ")

class TrainingConfig(BaseModel):
    """Configuration for the training process"""
    learning_rate: float = Field(default=1e-3, description="Learning rate for the optimizer")
    num_epochs: int = Field(default=100, description="Number of training epochs")
    # gpus: int = Field(default=1, description="Number of GPUs to use for training")
    accelerator: str = Field(default="auto", description="Type of accelerator to use")
    devices: Union[int, str] = Field(default="auto", description="Number of devices to use for training (e.g., 'auto', 2, or [0, 1])")
    strategy: str = Field(default='ddp_find_unused_parameters_true', description="The training strategy")
    precision: int = Field(default=32, description="Training precision (e.g., 16 for mixed precision)")
    patience: int = Field(default=10, description="Patience for early stopping")
    min_delta: float = Field(default=1e-4, description="Minimum delta for early stopping")
    checkpoint_path: str = Field(default="./checkpoints", description="Path to save checkpoints")
    training_result_prefix:str = Field(default="satellite_trajectory_pred", description="prefix to the fie")
    log_every_n_steps: int = Field(default=10, description="Log every n steps during training")
    fast_dev_run:bool=Field(default=False, description="Run one batch per epoch if True")

class EnvironmentConfig(BaseModel):
    """Configuration for the environment and logging"""
    output_dir: str = Field(default="./output", description="Directory to save outputs")
    experiment_name: str = Field(default="satellite_prediction_v6", description="Name of the experiment")
    output_dir_prefix: str = Field(default="satellite_trajectory_pred", description="Prefix for the output directory")

    @field_validator('output_dir')
    def create_dir(cls, v):
        Path(v).mkdir(parents=True, exist_ok=True)
        return v

class ExperimentConfig(BaseModel):
    """Experiment and logging configuration"""
    experiment_name: str = Field(default="baseline_experiment", description="Experiment name")
    log_frequency: int = Field(default=10, gt=0, description="Logging frequency (epochs)")
    seed: int = Field(default=42, ge=0, description="Random seed for reproducibility")
    device: Literal["auto", "cpu", "cuda", "mps"] = Field(default="auto", description="Device to use")
    enable_plot: bool = Field(default=True, description="Enable plots in the experiment flow")
    dry_run: bool = Field(default=False, description="Just run a dy run of the experiment")

def _deep_update(base_dict: dict, update_dict: dict):
    for key, value in update_dict.items():
        if isinstance(value, dict) and key in base_dict and isinstance(base_dict.get(key), dict):
            _deep_update(base_dict[key], value)
        else:
            base_dict[key] = value


class ConfigV6(BaseModel):
    name: str = Field(default="default_config.json", description="The config file name")
    """Main configuration class"""
    tle: TLEDataConfig = Field(default_factory=TLEDataConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    env: EnvironmentConfig = Field(default_factory=EnvironmentConfig)
    experiment: ExperimentConfig = Field(default_factory=ExperimentConfig)
    run_dummy_generation: bool = Field(default=False, description="Run data generation stage")
    run_build_dataset: bool = Field(default=False, description="Generate dataset")
    run_training: bool = Field(default=True, description="Run training stage")
    run_validation: bool = Field(default=True, description="Run validation stage")
    run_testing: bool = Field(default=True, description="Run testing stage")
    load_from_checkpoint: Optional[str] = Field(default=None, description="Path to a checkpoint to load from")
    artifact_version: Optional[str] = Field(default=None, description="Dated version for artifacts created by this configuration")
    downloaded_data_path: Optional[str] = Field(default="downloaded_data", description="Path to downloaded data")
    generated_data_path: Optional[str] = Field(default="generated_data", description="Path to generated test dataloaders and earth points data")
    output_path: Optional[str] = Field(default="output", description="Path to store the training output")
    base_path:  Optional[str] = Field(default=".")

    @classmethod
    def from_file(cls, file_path: str) -> 'ConfigV6':
        """Load and validate a ConfigV6 from a JSON file."""
        with open(file_path, 'r') as f:
            data = json.load(f)
        return cls.model_validate(data)

    def to_file(self, file_path: str):
        """Write this config to a JSON file."""
        with open(file_path, 'w') as f:
            json.dump(self.model_dump(), f, indent=4)

    def update_from_dict(self, updates: dict) -> 'Config':
        """Create new config with updates applied"""
        current_dict = self.model_dump()
        _deep_update(current_dict, updates)
        return ConfigV6.model_validate(current_dict)
