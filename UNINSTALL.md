# Uninstall

The plugin has no installer entry in Windows and writes nothing to the registry. Removing it means deleting its folders.

1. **Close Nuke** and let any solve finish. If unsure, look in Task Manager: a running solve shows as `python.exe` using the GPU.
2. **Nuke start-up file.** Open `C:\Users\<you>\.nuke\init.py` and delete the line that adds this plugin: `nuke.pluginAddPath("<your path>/ST-MATTE_ANYTHING/nuke")`. Leave the rest of the file. If you set the `NUKE_PATH` variable instead, remove this folder from it.
3. **Cache folder.** Plates, masks, mattes and the job queue are in the folder named by `cache_root` in `nuke/matanyone2_config.json` (as shipped, `C:/matanyone2_cache`; if that setting is empty, `C:\Users\<you>\matanyone2_cache`). A node can also use its own "cache folder". **Look inside first:** Nuke scripts that show a loaded matte read it from here, so copy any mattes you want to keep.
4. **Plugin folder.** Delete it. It holds the Python environment (`venv`, about 5 GB), the MatAnyone2 source, the model and, if you made one, `wheelhouse` (about 3 GB). Shot folders you matted with the command line tool are only affected if you kept them inside this folder.

**What may be left**

- pip keeps downloaded packages in its own cache, shared by all your Python projects. `pip cache purge` empties it for all of them.
- Python 3.11, Git and uv, if you installed them for this plugin.
- Nuke scripts that contain the node open with an error about an unknown node "MatAnyone2". Before uninstalling, render the mattes to files and replace the node with a Read.

**Reinstall only:** rename or delete just the `venv` folder and run `install_windows.bat` again. The model and your settings stay.
