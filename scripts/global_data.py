"""
Extracted features. Use the index of this list to use with iloc[]

0. Kinetic Global
1. Kinetic Chest
2. Directness Head
3. Density
4. left wrist ke
5. right wrist ke
6. left ankle ke
7. right ankle ke
8. head ke
9. crouch density
10. left leg density
11. right leg density
12. left hand density
13. right hand density
14. head density
15. arto inferiore
16. gamba
17. coscia
18. coscia dx
19. coscia sx
20. gamba sx
21. gamba dx
22. braccio sx
23. braccio dx
24. avambraccio sx
25. avambraccio dx
26. ARIEL speed magnitude
27. ARIEL speed X component
28. ARIEL speed Y component
29. ARIEL speed Z component
30. ARIEL acceleration magnitude
31. ARIEL acceleration X component
32. ARIEL acceleration Y component
33. ARIEL acceleration Z component
34. ARIEL jerk magnitude
35. ARIEL jerk X component
36. ARIEL jerk Y component
37. ARIEL jerk Z component
38. STRN speed magnitude
39. STRN speed X component
40. STRN speed Y component
41. STRN speed Z component
42. STRN acceleration magnitude
43. STRN acceleration X component
44. STRN acceleration Y component
45. STRN accelerationZ component
46. STRN jerk magnitude
47. STRN jerk X component
48. STRN jerk Y component
49. STRN jerk Z component
50. RHEL speed magnitude
51. RHEL speed X component
52. RHEL speed Y component
53. RHEL speed Z component
54. RHEL acceleration magnitude
55. RHEL acceleration X component
56. RHEL acceleration Y component
57. RHEL acceleration Z component
58. RHEL jerk magnitude
59. RHEL jerk X component
60. RHEL jerk Y component
61. RHEL jerk Z component
62. LHEL speed magnitude
63. LHEL speed X component
64. LHEL speed Y component
65. LHEL speed Z component
66. LHEL acceleration magnitude
67. LHEL acceleration X component
68. LHEL acceleration Y component
69. LHEL acceleration Z component
70. LHEL jerk magnitude
71. LHEL jerk X component
72. LHEL jerk Y component
73. LHEL jerk Z component
74. RPLM speed magnitude
75. RPLM speed X component
76. RPLM speed Y component
77. RPLM speed Z component
78. RPLM acceleration magnitude
79. RPLM acceleration X component
80. RPLM acceleration Y component
81. RPLM acceleration Z component
82. RPLM jerk magnitude
83. RPLM jerk X component
84. RPLM jerk Y component
85. RPLM jerk Z component
86. LPLM speed magnitude
87. LPLM speed X component
88. LPLM speed Y component
89. LPLM speed Z component
90. LPLM acceleration magnitude
91. LPLM acceleration X component
92. LPLM acceleration Y component
93. LPLM acceleration Z component
94. LPLM jerk magnitude
95. LPLM jerk X component
96. LPLM jerk Y component
97. LPLM jerk Z component





"""
# list of features. To access its name or its value while using iloc
FEATURES=[
    "kinetic_global",
    "kinetic_chest",
    "directness_head",
    "density",
    "left_wrist_ke",
    "right_wrist_ke",
    "left_ankle_ke",
    "right_ankle_ke",
    "head_ke",
    "crouch_density",
    "left_leg_density",
    "right_leg_density",
    "left_hand_density",
    "right_hand_density",
    "head_density",
    "arto_inferiore",
    "gamba",
    "coscia",
    "coscia_dx",
    "coscia_sx",
    "gamba_sx",
    "gamba_dx",
    "braccio_sx",
    "braccio_dx",
    "avambraccio_sx",
    "avambraccio_dx",
    "ARIEL_speed_magnitude",
    "ARIEL_speed_X_component",
    "ARIEL_speed_Y_component",
    "ARIEL_speed_Z_component",
    "ARIEL_acceleration_magnitude",
    "ARIEL_acceleration_X_component",
    "ARIEL_acceleration_Y_component",
    "ARIEL_acceleration_Z_component",
    "ARIEL_jerk_magnitude",
    "ARIEL_jerk_X_component",
    "ARIEL_jerk_Y_component",
    "ARIEL_jerk_Z_component",
    "STRN_speed_magnitude",
    "STRN_speed_X_component",
    "STRN_speed_Y_component",
    "STRN_speed_Z_component",
    "STRN_acceleration_magnitude",
    "STRN_acceleration_X_component",
    "STRN_acceleration_Y_component",
    "STRN_acceleration_Z_component",
    "STRN_jerk_magnitude",
    "STRN_jerk_X_component",
    "STRN_jerk_Y_component",
    "STRN_jerk_Z_component",
    "RHEL_speed_magnitude",
    "RHEL_speed_X_component",
    "RHEL_speed_Y_component",
    "RHEL_speed_Z_component",
    "RHEL_acceleration_magnitude",
    "RHEL_acceleration_X_component",
    "RHEL_acceleration_Y_component",
    "RHEL_acceleration_Z_component",
    "RHEL_jerk_magnitude",
    "RHEL_jerk_X_component",
    "RHEL_jerk_Y_component",
    "RHEL_jerk_Z_component",
    "LHEL_speed_magnitude",
    "LHEL_speed_X_component",
    "LHEL_speed_Y_component",
    "LHEL_speed_Z_component",
    "LHEL_acceleration_magnitude",
    "LHEL_acceleration_X_component",
    "LHEL_acceleration_Y_component",
    "LHEL_acceleration_Z_component",
    "LHEL_jerk_magnitude",
    "LHEL_jerk_X_component",
    "LHEL_jerk_Y_component",
    "LHEL_jerk_Z_component",
    "RPLM_speed_magnitude",
    "RPLM_speed_X_component",
    "RPLM_speed_Y_component",
    "RPLM_speed_Z_component",
    "RPLM_acceleration_magnitude",
    "RPLM_acceleration_X_component",
    "RPLM_acceleration_Y_component",
    "RPLM_acceleration_Z_component",
    "RPLM_jerk_magnitude",
    "RPLM_jerk_X_component",
    "RPLM_jerk_Y_component",
    "RPLM_jerk_Z_component",
    "LPLM_speed_magnitude",
    "LPLM_speed_X_component",
    "LPLM_speed_Y_component",
    "LPLM_speed_Z_component",
    "LPLM_acceleration_magnitude",
    "LPLM_acceleration_X_component",
    "LPLM_acceleration_Y_component",
    "LPLM_acceleration_Z_component",
    "LPLM_jerk_magnitude",
    "LPLM_jerk_X_component",
    "LPLM_jerk_Y_component",
    "LPLM_jerk_Z_component",
]

# Each file/video contains 98 timeseries. One column, one feature, one timeseries
TIMESERIES=[
    "..\in\cora1_in.txt",
    "..\in\cora4_05_in.txt",
    "..\in\cora4_08_in.txt",
    "..\in\cora5_in.txt",
    "..\in\cora14_in.txt",
    "..\in\marianne7_in.txt",
    "..\in\marianne8_in.txt",
    "..\in\marianne10_in.txt",
    "..\in\marianne18_in.txt",
    "..\in\marianne19_in.txt",
    "..\in\marianne24_in.txt",
    "..\in\marianne26_in.txt",
    "..\in\marianne41_in.txt",
    "..\in\marianne42_in.txt",
    "..\in\marianne43_in.txt",
    "..\in\marianne47_in.txt",
    "..\in\marianne48_in.txt",
    "..\in\muriel18_in.txt",
    "..\in\muriel26_in.txt",
    "..\in\muriel27_in.txt",
    "..\in\muriel30_in.txt"
]

# Groundtruth of each video
GROUNDTRUTH=[
    "..\gt\cora_gt_2019-08-08_t001_video01.txt",
    "..\gt\cora_gt_2019-05-22_t004_video01.txt",
    "..\gt\cora_gt_2019-08-08_t004_video01.txt",
    "..\gt\cora5_gt.txt",
    "..\gt\cora_gt_2019-08-08_t014_video01.txt",
    "..\gt\marianne_gt_2016-03-22_t007_video01.txt",
    "..\gt\marianne_gt_2016-03-22_t008_video01.txt",
    "..\gt\marianne_gt_2016-03-22_t010_video01.txt",
    "..\gt\marianne_gt_2016-03-22_t018_video01.txt",
    "..\gt\marianne_gt_2016-03-22_t019_video01.txt",
    "..\gt\marianne_gt_2016-03-22_t024_video01.txt",
    "..\gt\marianne_gt_2016-03-22_t026_video01.txt",
    "..\gt\marianne_gt_2016-03-22_t041_video01.txt",
    "..\gt\marianne_gt_2016-03-22_t042_video01.txt",
    "..\gt\marianne_gt_2016-03-22_t043_video01.txt",
    "..\gt\marianne_gt_2016-03-22_t047_video01.txt",
    "..\gt\marianne_gt_2016-03-22_t048_video01.txt",
    "..\gt\muriel_gt_2016-03-21_t018_video01.txt",
    "..\gt\muriel_gt_2016-03-21_t026_video01.txt",
    "..\gt\muriel_gt_2016-03-21_t027_video01.txt",
    "..\gt\muriel_gt_2016-03-23_t030_video01.txt"
]

MODEL_GRID = {
        "window_size": ['suss'],
        "distance": ['euclidean_distance'],
        "score":['roc_auc','f1'],
        "early_stopping": [True,False],
        "k_neighbours":[1,3,5,7,9],
        "n_jobs":[4]
    }
PARAM_GRID = {
        "maj_margin": [80,100,120],
        "maj_thre": [1,2,3],
        "zone_margin":[80,100,120],
        "del_margin": [80,100,120],
        "dtw_threshold":[80,100,120]
    }

ARIEL_EL=[26,27,28,29,30,31,32,33,34,35,36,37,2,8,14,0,3]
STRN_EL=[38,39,40,41,42,43,44,45,46,47,48,49,1,9,0,3]
RHEL_EL=[50,51,52,53,54,55,56,57,58,59,60,61,7,11,16,17,18,21,0,3]
LHEL_EL=[62,63,64,65,66,67,68,69,70,71,72,73,6,10,16,17,19,20,0,3]
RPLM_EL=[74,75,76,77,78,79,80,81,82,83,84,85,5,13,15,23,25,0,3]
LPLM_EL=[86,87,88,89,90,91,92,93,94,95,96,97,4,12,15,22,24,0,3]

IGNORE_ZONES={
    0: [(18, 19),(-1, None)],
    1: [(None, 0), (-1, None)],
    2: [(-2,-1), (None, 0)],
    4: [(None, 0)],
    5: [(None, 0)],
    17: [(0, 1), (-1, None)],
    18: [(0, 1)],
    20: [(26, 27), (-1, None)]
}
