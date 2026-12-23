The obx-delta algorithm allows you to choose which gyros to forcefully disable and which to keep enabled. The selection is based solely on {ratio}p



The script automatically inserts the necessary frames based on the source video and preset, and uses safe resolution values that do not trigger a permanent ban



For the HQ method (no compression), targeting 576p, 720p and 1080p, use \`py obx-delta.py -i {input.mp4} -o {output.mp4} --enable-nal-opt --preset hq\`



For the enhanced method, targeting 480p and 576p, use py obx-delta.py -i {input.mp4} -o {output.mp4} --enable-nal-opt --preset enhanced



You can also specify a custom expression in the preset, for example, --preset +576;-720; -1080, which means that 576 is forced to be allowed, while 720 and 1080 are forced to be disallowed



\--enable-nal-opt resizes the NAL units of patched frames to prevent crashes in the TikTok player
