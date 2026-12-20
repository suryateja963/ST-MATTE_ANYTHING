import nuke
import matanyone2_nuke

nuke.menu("Nodes").addCommand("AI/MatAnyone2", "matanyone2_nuke.create_node()", icon="Keyer.png")
