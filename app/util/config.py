import os

class Config:
    """
    Main config option to allow easy configuration of software.
    """
    com_config = {
        "model_path": os.path.join(os.path.dirname(__file__), '..', 'com', 'models', 'pose_landmarker_full.task'),
        
    }

    vo_config = {

    }

    fv_sync_config = {

    }