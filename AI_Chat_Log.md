# AI declaration and chat log

**Project:** CA2_SmartTech — training a steering model for the Udacity driving simulator  
**Feature:** Remote GPU training with Vast.ai  
**Date:** 9 December 2026  
**AI tool:** OpenAI Codex

I used Codex to write and revise the launcher that runs my training code on Vast.ai. I selected the GPU offers, started the paid runs from my terminal, and shared the output when something failed. Codex used those logs to diagnose issues and edit the scripts. The entries below summarize the exchanges.

| What I asked or reported | What Codex contributed | What happened in practice |
|---|---|---|
| “can you write train_model.sh script to use vast.ai server, and use vast_ai ssh key” | Wrote an SSH launcher that uploads the training code, dependency files, driving log and camera images. It uses the local SSH identity to connect. | I could train on an existing instance and download the saved Keras model to a separate run folder. |
| “can you use it to create an instance, train model, delete instance in a script?” | Added a mode that accepts a Vast.ai offer ID, rents a GPU instance, waits for SSH, trains, verifies the downloaded model with SHA-256, and requests deletion. | Codex tested the workflow with simulated CLI and SSH responses. I launched the actual rentals. |
| “can you do a python script?” and “I created a new folder cli, move files there” | Moved the workflow into Python, separated rental management from training, and kept a small shell entry point. | The remote setup installs the locked project dependencies, checks GPU visibility and starts the project's training code. [Python launcher](cli/train_model.py) · [Rental management](cli/vast_instance.py) · [Remote setup](cli/remote_train.sh) |
| The create response reported failure but returned an instance ID. When I declined the deletion prompt, the instance was still listed as loading. | Revised the launcher to check the returned contract ID, use noninteractive deletion for rentals it creates, and verify removal. Added an option to attach to an existing instance by ID. | I could reuse the loading rental. Attaching to an existing instance leaves its eventual deletion to me. |
| Training completed, but downloading the steering histogram failed. | Found that the plotting code displayed the histogram without saving it. Updated training to save the PNG and the launcher to discover which plots the server produced. | The model and learning curves had already downloaded. Codex verified the local model could be loaded and regenerated the missing histogram from the recorded data. [Run log](runs/vast-20261209T202013Z-ssfw3d_e/training.log) |

The training log records what happened on the remote machine. A simulated test of the launcher checks its control flow; driving performance comes from testing the downloaded model in the simulator.


Also for a simulator debugging