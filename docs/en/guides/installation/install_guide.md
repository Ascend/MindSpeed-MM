# MindSpeed MM Installation Guide

  This document describes how to quickly install MindSpeed MM (a multimodal model suite) in the PyTorch framework.

## Supported Hardware and OSs

**Table 1** Supported product hardware

| Product | Support for Training |
|--|:-:|
|<term>Ascend 950PR&950DT products</term>|√|
|<term>Atlas A3 training products</term>|√|
|<term>Atlas A3 inference products</term>|x|
|<term>Atlas A2 training products</term>|√|
|<term>Atlas A2 inference products</term>|x|
|<term>Atlas 200I/500 A2 inference products</term>|x|
|<term>Atlas inference products</term>|x|
|<term>Atlas training products</term>|x|

> [!NOTE]
>
> In the table, "√" indicates that the product is supported, and "x" indicates that the product is not supported.

- For the operating systems supported by each hardware product in physical machine deployment scenarios<!--, see the [Compatibility Query Assistant](<https://www.hiascend.com/document/detail/en/CANNCommunityEdition/920/softwareinst/instg/instg_0101.html?OS=openEuler&InstallType=netyum>)-->.

- For the operating systems supported by each hardware product in virtual machine and container deployment scenarios, see the "[Operating System Compatibility](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/900/softwareinst/instg/instg_0101.html?OS=openEuler&InstallType=netyum)" section in *CANN Software Installation*.

## Installation Preparations

See [Related Product Version Compatibility](../../release_notes_mm.md#related-product-version-compatibility) in *Release Notes* to download and install the corresponding software versions.

> [!NOTE]
>
> You are advised to use a non-root user to install and run the program, and to properly control permissions on the installer directories and files: set folder permissions to 750 and file permissions to 640. You can control the permissions of installed files by setting umask, for example to 0027. For more security-related information, see the "File Permission Control" description for each component in the [Security Statement](../../../../SECURITYNOTE.md).

Download the [firmware and driver](https://www.hiascend.com/hardware/firmware-drivers) and select the community or commercial version of the firmware and driver for your operating system and hardware product model.
Run the following commands to install:

```shell
chmod +x Ascend-hdk-<chip_type>-npu-driver_<version>_linux-<arch>.run
chmod +x Ascend-hdk-<chip_type>-npu-firmware_<version>.run
./Ascend-hdk-<chip_type>-npu-driver_<version>_linux-<arch>.run --full --force
./Ascend-hdk-<chip_type>-npu-firmware_<version>.run --full
```

## Installing MindSpeed MM

### Method 1: Installation Using an Image

> [!NOTE]
>
> - Before using an image, confirm the machine model. The latest images support only the AArch64 architecture. Run the uname -a command to check whether the current environment meets the requirements.
> - The matching images have CANN 9.2.0 and the TorchNPU 26.2.0 plug-in preinstalled. Select one as required.
> - If the current environment is incompatible with the provided images, use [Method 2: Installation from Source](#method-2-installation-from-source).
> - New images will be released for the master branch later. If you need to build a custom image, see [Image Overview](../../../../docker/OVERVIEW.md).

1. Pull an image.

   The latest images match the [MindSpeed MM 26.2.0 branch](https://gitcode.com/Ascend/MindSpeed-MM/tree/26.2.0). This image will be available soon. For now, you can use the image for the MindSpeed MM 26.1.0 branch. [Pull the image](https://www.hiascend.com/en/developer/ascendhub/detail/6857f6fc2cfa4a678710a7075426ee5e) as needed.

   <!-- npu="950" id1 -->
   - <term>Ascend 950PR&950DT products</term>: v26.1.0-cann9.1.0-torch_npu2.7.1.post8-950-openeuler24.03-py3.11

   - <term>Ascend 950PR&950DT products</term>: v26.1.0-cann9.1.0-torch_npu2.7.1.post8-950-ubuntu22.04-py3.11
   <!-- end id1 -->

   <!-- npu="A3" id2 -->
   - <term>Atlas A3 training products</term>: v26.1.0-cann9.1.0-torch_npu2.7.1.post8-a3-openeuler24.03-py3.11

   - <term>Atlas A3 training products</term>: v26.1.0-cann9.1.0-torch_npu2.7.1.post8-a3-ubuntu22.04-py3.11
   <!-- end id2 -->
   
   <!-- npu="910b" id3 -->
   - <term>Atlas A2 training products</term>: v26.1.0-cann9.1.0-torch_npu2.7.1.post8-910b-openeuler24.03-py3.11

   - <term>Atlas A2 training products</term>: v26.1.0-cann9.1.0-torch_npu2.7.1.post8-910b-ubuntu22.04-py3.11
   <!-- end id3 -->

   ```bash
      # Check whether the image is pulled successfully
      docker image list
   ```

2. Create a container.

   ```bash
    # Mount the image
    docker run -dit --ipc=host --network host --name 'container_name' --privileged -v /usr/local/Ascend/driver:/usr/local/Ascend/driver -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware -v /usr/local/sbin/:/usr/local/sbin/ -v /home/:/home/ -v /data/:/data image_name:tag /bin/bash
   ```

   By default, the driver and firmware are installed in `/usr/local/Ascend`. If the actual paths are different, modify the paths in the command.

   By default, the container initializes the NPU driver and CANN environment. To install new versions, replace them or manually run the `source` command. For details, see `~/.bashrc` in the container.

    - Example 1: Basic run

      ```bash
      docker run -it --rm \
          mindspeed-mm:v26.1.0-cann9.1.0-torch_npu2.7.1.post8-a3-openeuler24.03-py3.11 bash
      ```

    - Example 2: Run with an NPU device (`/dev/davinci1` as an example)

      ```bash
      # Modify the ascend-toolkit path based on the actual environment
      # Assume that the NPU device is installed at /dev/davinci1 and the NPU driver is installed in /usr/local/Ascend
      docker run -it --rm \
          --device=/dev/davinci1 \
          --device=/dev/davinci_manager \
          --device=/dev/devmm_svm \
          --device=/dev/hisi_hdc \
          -v /usr/local/dcmi:/usr/local/dcmi \
          -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
          -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \
          -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
          -v /etc/ascend_install.info:/etc/ascend_install.info \
          mindspeed-mm:v26.1.0-cann9.1.0-torch_npu2.7.1.post8-a3-openeuler24.03-py3.11 bash
      ```

    - Example 3: Run with a mounted data directory (`/dev/davinci1` as an example)

      ```bash
      # Modify the ascend-toolkit path based on the actual environment
      docker run -it --rm \
          --device=/dev/davinci1 \
          --device=/dev/davinci_manager \
          --device=/dev/devmm_svm \
          --device=/dev/hisi_hdc \
          -v /usr/local/dcmi:/usr/local/dcmi \
          -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
          -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \
          -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
          -v /etc/ascend_install.info:/etc/ascend_install.info \
          -v /path/to/data:/data \
          -v /path/to/weights:/weights \
          mindspeed-mm:v26.1.0-cann9.1.0-torch_npu2.7.1.post8-a3-openeuler24.03-py3.11 bash
      ```

    For parameter configuration details, see [Build Script Parameter Description](../../../../docker/OVERVIEW.md#build-script-parameter-description) in the MindSpeed MM Docker image overview.

3. Access the container and check the environment status.

   ```bash
    # Query the ID/name of running local containers
    docker ps -a
    # Enter the container
    docker exec -it container_name bash
    # Verify whether the NPU is functioning properly
    npu-smi info
   ```

4. Install MindSpeed MM and its dependencies. You can configure the list of third-party dependencies in [pyproject.toml](../../../../pyproject.toml).

      ```shell
      pip install -e .
      ```

      > [!NOTE]
      >
      > If a prompt such as `pip's dependency resolver ... dependency conflicts` regarding the transformers version appears during installation, this is a known phenomenon and does not affect the actual installation result of MindSpeed MM. You can verify it with `pip show mindspeed-mm`.

### Method 2: Installation from Source

You can install MindSpeed MM in either of the following ways:

  - Manual installation: Flexibly specify the third-party dependencies and MindSpeed MM to use.
  - One-click installation: Quickly install the latest matching third-party dependencies and MindSpeed MM. Currently, only the Qwen3 and Qwen3.5 models support this method. Select a method based on your actual requirements.

#### One-Click Installation

  Currently, the [Qwen3-VL](https://gitcode.com/Ascend/MindSpeed-MM/blob/26.0.0/examples/qwen3vl/README.md) and [Qwen3.5](https://gitcode.com/Ascend/MindSpeed-MM/tree/26.0.0/examples/qwen3_5) models support one-click installation.

  The one-click command installs PyTorch, TorchNPU, Megatron-LM, MindSpeed, and MindSpeed MM in sequence. Because the adaptability of Megatron-LM to the `pip install` method still needs improvement, it is used by copying the source code.

  The installation of the Qwen3.5 model is used as an example.

  1. Obtain the MindSpeed MM repository and go to the repository root directory.

      ```bash
        git clone https://gitcode.com/Ascend/MindSpeed-MM.git
        cd MindSpeed-MM
        git checkout master
      ```

  2. Run the following command to perform one-click installation.

      ```bash
        bash scripts/install.sh --msid eb10b92 && bash examples/qwen3_5/install_extensions.sh
      ```

      **Table 2** Options of the scripts/install.sh file

        | Parameter | Description | Mandatory | Value Range |
        |--|--|--|:-:|
        |-t, --torchversion|Specifies the current torch version|No|2.7.1 or 2.10.0|
        |-m, --msid|Specifies the commit ID of the MindSpeed acceleration library installed from source|Yes|Commit ID of the latest MindSpeed release version|
        | -y, --yes | Confirms reinstallation of all software. | No | - |
        | -n, --no | Automatically skips installation of third-party dependencies. | No | - |
        | -mt, --megatron | Installs Megatron-LM. | No | Megatron-LM 0.12.0 is installed by default. |
        | -h, --help | Displays installation help. | No | - |

      > CANN is not installed by this script. Obtain the installer from the official Ascend channels and verify its signature before running it.

  3. If PyTorch or TorchNPU is already installed, perform the following steps; if not, skip this step.

      The following information in the console indicates that PyTorch 2.6.0 and TorchNPU 2.6.0 are already installed in the environment. To install new versions of PyTorch and TorchNPU, enter `y`; to keep the installed PyTorch and TorchNPU, enter `n`.

        ```text
        Version check results:
        Currently installed torch version: 2.6.0, target version: 2.10.0
        Currently installed torch_npu version: 2.6.0, target version: 2.10.0
        Version mismatch detected. Continue installation? (y/n)
        ```

  4. Check whether the installation succeeded. If the following information is printed in the console, the installation succeeded.

      ```text
      mindspeed mm successfully installed!
      ```

#### Manual Installation

  This method applies to users who install PyTorch and other third-party libraries separately for development and debugging.

  1. Activate the environment.

      ```bash
      # Activate the Python 3.12 environment created above
      conda create -n test python=3.12
      conda activate test
      ```

  2. Install CANN.

      Install matching versions of the NPU driver and firmware and the CANN software (Toolkit, ops, and NNAL), and configure the CANN environment variables. For details, see [CANN Software Installation](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/900/softwareinst/instg/instg_0000.html).

      CANN provides a process-level environment variable setup script. Before running service code on an NPU in training or inference scenarios, you must run this script; otherwise, the service code cannot run.

        ```shell
        source /usr/local/Ascend/cann/set_env.sh
        source /usr/local/Ascend/nnal/atb/set_env.sh
        ```

       The preceding commands use the default paths after installation by the root user as examples. Replace them with the actual paths of `set_env.sh`.

  3. Install PyTorch and TorchNPU.

      Install matching versions of PyTorch and TorchNPU as instructed. For details, see [TorchNPU Quick Installation](https://www.hiascend.com/en/developer/software/ai-frameworks/pytorch/download?versionId=175&ids=89dda9ba9de741349efa03687a487678%2C98%2C107%2C1%2C6%2C177%2C).

      > [!NOTE]
      >
      > - For more TorchNPU plug-in versions, click [Link](https://gitcode.com/ascend/pytorch/releases).
      > - For TorchNPU-related documents, see [TorchNPU Usage Guide](https://www.hiascend.com/document/detail/en/Pytorch/latest/index/index.html).

  4. Obtain the MindSpeed MM and Megatron-LM source code.

      ```shell
      git clone https://gitcode.com/Ascend/MindSpeed-MM.git
      git clone https://github.com/NVIDIA/Megatron-LM.git
      cd Megatron-LM
      git checkout core_v0.12.1
      cp -r megatron ../MindSpeed-MM/
      cd ..
      cd MindSpeed-MM
      ```

  5. Obtain the source code of the MindSpeed acceleration library and install it.

      ```shell
      # Obtain the source code
      git clone https://gitcode.com/Ascend/MindSpeed.git
      # Switch to a specific branch or commit ID as required
      cd MindSpeed
      git checkout 26.2.0_core_r0.12.1
      # Install the acceleration library
      pip install -r requirements.txt
      pip install -e .
      cd ..
      ```

  6. Install MindSpeed MM and its dependencies. You can configure the list of third-party dependencies in [pyproject.toml](../../../../pyproject.toml).

      ```shell
      pip install -e .
      ```

      > [!NOTE]
      >
      > If a prompt such as `pip's dependency resolver ... dependency conflicts` regarding the transformers version appears during installation, this is a known phenomenon and does not affect the actual installation result of MindSpeed MM. You can verify it with `pip show mindspeed-mm`.

  7. (Optional) Install Triton-Ascend.

      To install the corresponding version of Triton-Ascend, please refer to [Triton-Ascend Installation Guide](https://triton-ascend.readthedocs.io/en/latest/installation_guide.html) to obtain the matching Triton-Ascend installation command.

      The following installation command can be used as a reference:

      ```shell
      # Note: For Triton-Ascend 3.2.0 and earlier, Triton-Ascend and Triton cannot coexist. You need to uninstall the community Triton first, then install Triton-Ascend.
      pip install triton-ascend==3.2.2 --extra-index-url=https://mirrors.huaweicloud.com/ascend/repos/pypi
      ```
