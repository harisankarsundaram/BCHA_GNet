"""
Defines the canonical ontology for the BCHA-Core project.
"""

# ── 1. COCO-17 Joint Topology ──
COCO_JOINTS = [
    'nose',            # 0
    'left_eye',        # 1
    'right_eye',       # 2
    'left_ear',        # 3
    'right_ear',       # 4
    'left_shoulder',   # 5
    'right_shoulder',  # 6
    'left_elbow',      # 7
    'right_elbow',     # 8
    'left_wrist',      # 9
    'right_wrist',     # 10
    'left_hip',        # 11
    'right_hip',       # 12
    'left_knee',       # 13
    'right_knee',      # 14
    'left_ankle',      # 15
    'right_ankle'      # 16
]

COCO_EDGES = [
    (15, 13), (13, 11), (16, 14), (14, 12),  # legs
    (11, 12),                                # pelvis (hip connection)
    (5, 11), (6, 12),                        # torso (shoulder to hip)
    (5, 6),                                  # shoulders
    (5, 7), (7, 9), (6, 8), (8, 10),         # arms
    (1, 2), (0, 1), (0, 2), (1, 3), (2, 4),  # face
    (0, 5), (0, 6)                           # neck/nose to shoulders (approximation)
]

# ── 2. Canonical Exercise Mapping ──
CANONICAL_EXERCISES = {
    # Fit3D → canonical
    'squat': 'squat', 'pushup': 'push_up', 'diamond_pushup': 'push_up',
    'deadlift': 'deadlift', 'burpees': 'burpees',
    'dumbbell_biceps_curls': 'bicep_curl', 'dumbbell_hammer_curls': 'bicep_curl',
    'drag_curl': 'bicep_curl', 'dumbbell_curl_trifecta': 'bicep_curl',
    'barbell_row': 'row', 'barbell_dead_row': 'row', 'one_arm_row': 'row',
    'dumbbell_overhead_shoulder_press': 'shoulder_press',
    'neutral_overhead_shoulder_press': 'shoulder_press',
    'side_lateral_raise': 'lateral_raise', 'dumbbell_scaptions': 'lateral_raise',
    'overhead_trap_raises': 'lateral_raise', 'w_raise': 'lateral_raise',
    'barbell_shrug': 'shrug', 'dumbbell_high_pulls': 'high_pull',
    'band_pull_apart': 'pull_apart', 'dumbbell_reverse_lunge': 'lunge',
    'mule_kick': 'mule_kick', 'clean_and_press': 'clean_and_press',
    'man_maker': 'man_maker', 'overhead_extension_thruster': 'thruster',
    'standing_ab_twists': 'ab_twist',
    
    # MMFit → canonical
    'squats': 'squat', 'pushups': 'push_up', 'lunges': 'lunge',
    'situps': 'sit_up', 'bicep_curls': 'bicep_curl',
    'dumbbell_rows': 'row', 'dumbbell_shoulder_press': 'shoulder_press',
    'tricep_extensions': 'tricep_extension',
    'lateral_shoulder_raises': 'lateral_raise',
    'jumping_jacks': 'jumping_jack',
}



# --- Ontology Scopes ---
CORE_CLASSES = [
    'bicep_curl',
    'lateral_raise',
    'row',
    'push_up',
    'shoulder_press'
]

EXTENDED_CLASSES = sorted(list(set(CANONICAL_EXERCISES.values())))

def get_canonical_class(dataset_label):
    from bcha_core.config import Config
    canonical = CANONICAL_EXERCISES.get(dataset_label.lower(), 'warmup')
    if canonical == 'warmup':
        return 'warmup'
        
    if Config.USE_EXTENDED_ONTOLOGY:
        return canonical
    else:
        # If we are using the core ontology, any class not in CORE_CLASSES is filtered out (treated as warmup)
        return canonical if canonical in CORE_CLASSES else 'warmup'

# UNIQUE_CLASSES must now reflect the active ontology for proper classification sizing
import sys
# We will define this dynamically at runtime or just load based on Config.
# However, since CLASS_TO_IDX is imported globally, we must set it using Config here.
from bcha_core.config import Config
if Config.USE_EXTENDED_ONTOLOGY:
    UNIQUE_CLASSES = EXTENDED_CLASSES + ['warmup']
else:
    UNIQUE_CLASSES = CORE_CLASSES + ['warmup']

CLASS_TO_IDX = {name: idx for idx, name in enumerate(UNIQUE_CLASSES)}
IDX_TO_CLASS = {idx: name for name, idx in CLASS_TO_IDX.items()}
NUM_CLASSES = len(UNIQUE_CLASSES)

# -----------------------------------------------------------------------------
# NTU-25 to COCO-17 Mapping
# -----------------------------------------------------------------------------
# NTU Kinect V2 has 25 joints. We extract the 17 that most closely match COCO.
# Note: COCO face joints (0-4) are approximated to NTU Head (3) as they are unused 
# in our core kinematics.
NTU_TO_COCO_MAP = [
    3,  # 0: Nose -> Head
    3,  # 1: L_Eye -> Head
    3,  # 2: R_Eye -> Head
    3,  # 3: L_Ear -> Head
    3,  # 4: R_Ear -> Head
    4,  # 5: L_Shoulder
    8,  # 6: R_Shoulder
    5,  # 7: L_Elbow
    9,  # 8: R_Elbow
    6,  # 9: L_Wrist
    10, # 10: R_Wrist
    12, # 11: L_Hip
    16, # 12: R_Hip
    13, # 13: L_Knee
    17, # 14: R_Knee
    14, # 15: L_Ankle
    18  # 16: R_Ankle
]

# -----------------------------------------------------------------------------
# MMFit (OpenPose-18) to COCO-17 Mapping
# -----------------------------------------------------------------------------
MMFIT_TO_COCO_MAP = [
    0,  # 0: Nose
    15, # 1: L_Eye
    14, # 2: R_Eye
    17, # 3: L_Ear
    16, # 4: R_Ear
    5,  # 5: L_Shoulder
    2,  # 6: R_Shoulder
    6,  # 7: L_Elbow
    3,  # 8: R_Elbow
    7,  # 9: L_Wrist
    4,  # 10: R_Wrist
    11, # 11: L_Hip
    8,  # 12: R_Hip
    12, # 13: L_Knee
    9,  # 14: R_Knee
    13, # 15: L_Ankle
    10  # 16: R_Ankle
]

# -----------------------------------------------------------------------------
# Fit3D (25-joint) to COCO-17 Mapping
# -----------------------------------------------------------------------------
FIT3D_TO_COCO_MAP = [
    0,  # 0: Nose
    16, # 1: L_Eye
    15, # 2: R_Eye
    18, # 3: L_Ear
    17, # 4: R_Ear
    5,  # 5: L_Shoulder
    2,  # 6: R_Shoulder
    6,  # 7: L_Elbow
    3,  # 8: R_Elbow
    7,  # 9: L_Wrist
    4,  # 10: R_Wrist
    12, # 11: L_Hip
    9,  # 12: R_Hip
    13, # 13: L_Knee
    10, # 14: R_Knee
    14, # 15: L_Ankle
    11  # 16: R_Ankle
]
