obx-multi works exclusively with audio and adds exactly 3 samples to the end of the audio file.

For greater reliability, each of the added samples triggers three different errors in auto_aresample (LFE+LFE2 -22 EINVAL, BL+BR -22 EINVAL, SL+SR -22 EINVAL).

In addition, it creates three audio tracks to ensure accurate audio detection.

py obx-multi.py -i input.mp4 -o output.mp4 
