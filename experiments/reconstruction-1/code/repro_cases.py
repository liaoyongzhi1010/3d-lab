"""The thin-structure stress test was added after inspecting the first cohort."""
import os

SPLIT = os.environ.get('CASE_SPLIT', 'repro')
NAMES = {
    'repro': [
        "STACKING_BEAR",
        "Jansport_School_Backpack_Blue_Streak",
        "Vtech_Roll_Learn_Turtle",
        "Threshold_Porcelain_Teapot_White",
        "Lovable_Huggable_Cuddly_Boutique_Teddy_Bear_Beige",
        "SORTING_TRAIN",
        "Sonny_School_Bus",
        "Elephant"
    ],
    'thin': [
        "3D_Dollhouse_TablePurple",
        "Animal_Planet_Foam_2Headed_Dragon",
        "Pony_C_Clamp_1440",
        "Breyer_Horse_Of_The_Year_2015",
        "Diamond_Visions_Scissors_Red",
        "Air_Hogs_Wind_Flyers_Set_Airplane_Red"
    ],
}[SPLIT]
