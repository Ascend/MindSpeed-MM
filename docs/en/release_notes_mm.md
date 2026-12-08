# Release Notes

## Key Features

MindSpeed MM adds support for the Kimi-K3, GLM5.3 NEXT, and MiniMax M3 models.

## Version Matching Notes

### Product Version Information

<table><tbody><tr><th class="firstcol" valign="top" width="26.25%"><p>Product Name</p>
</th>
<td class="cellrowborder" valign="top" width="73.75%"><p><span>MindSpeed MM</span></p>
</td>
</tr>
<tr><th class="firstcol" valign="top" width="26.25%"><p>Product Version</p>
</th>
<td class="cellrowborder" valign="top" width="73.75%" ><p>26.2.0</p>
</td>
</tr>
<tr><th class="firstcol" valign="top" width="26.25%"><p>Version Type</p>
</th>
<td class="cellrowborder" valign="top" width="73.75%" ><p>Release</p>
</td>
</tr>
<tr><th class="firstcol" valign="top" width="26.25%" id="mcps1.1.3.4.1"><p>Release Date</p>
</th>
<td class="cellrowborder" valign="top" width="73.75%" headers="mcps1.1.3.4.1 "><p>October 2026</p>
</td>
</tr>
<tr><th class="firstcol" valign="top" width="26.25%"><p>Maintenance Period</p>
</th>
<td class="cellrowborder" valign="top" width="73.75%"><p>6 months</p>
</td>
</tr>
</tbody>
</table>

> [!NOTE]
>
> For the version maintenance policy of MindSpeed MM, see [Version Maintenance](https://gitcode.com/Ascend/MindSpeed-MM#%E7%89%88%E6%9C%AC%E7%BB%B4%E6%8A%A4).

### Related Product Version Compatibility

**Table 1** MindSpeed MM compatibility table

| MindSpeed MM Version | MindSpeed Core Code Branch | Megatron Version | PyTorch Version | TorchNPU Version | CANN Version | Triton-Ascend Version | Python Version |
| ---------------- | ------------------ | ------------ | -----------  | ------------- |--------------------- |-----------------| ------------------- |
| master (under development) | master (under development) | core_v0.12.1 | 2.10.0 | Under development | Under development | Under development | Python 3.12 |
| 26.2.0 | 26.2.0_core_r0.12.1  | core_v0.12.1  | 2.10.0       | 26.2.0       | 9.2.0  | 3.2.2            | Python 3.12      |
| 26.1.0           | 26.1.0_core_r0.12.1 | core_v0.12.1  | 2.7.1       | 26.1.0        | 9.1.0  | 3.2.2           | Python 3.10      |
| 26.0.0           | 26.0.0_core_r0.12.1 | core_v0.12.1  | 2.7.1       | 26.0.0        | 9.0.0  | 3.2.1           | Python 3.10      |

> [!NOTE]
>
>- Users can select the MindSpeed MM code branch as needed to download the source code and perform installation.
>- The Triton-Ascend version is strongly bound to the CANN version. The use of Triton-Ascend must correspond one-to-one with the CANN version. For details, see [Triton-Ascend Compatibility](https://gitcode.com/Ascend/triton-ascend#%E5%85%BC%E5%AE%B9%E6%80%A7).

## Version Compatibility Notes

> [!NOTE]
>
> In the tables in this section, "/" indicates incompatibility, and "Y" indicates compatibility.

**Table 2** MindSpeed MM and TorchNPU version compatibility

<table style="table-layout: fixed; width: 531px"><colgroup>
<col style="width: 156px">
<col style="width: 88px">
<col style="width: 91px">
<col style="width: 98px">
<col style="width: 98px">
</colgroup>
<thead>
  <tr>
    <th rowspan="3">MindSpeed MM</th>
    <th colspan="5">TorchNPU Version</th>
  </tr>
  <tr>
    <th>7.2.0</th>
    <th>7.3.0</th>
    <th>26.0.0</th>
    <th>26.1.X</th>
    <th>26.2.X</th>
  </tr>
</thead>
<tbody>
  <tr>
    <td>26.0.0</td>
    <td>Y</td>
    <td>Y</td>
    <td>Y</td>
    <td>Y</td>
    <td>Y</td>
  </tr>
  <tr>
    <td>26.1.0</td>
    <td>Y</td>
    <td>Y</td>
    <td>Y</td>
    <td>Y</td>
    <td>Y</td>
  </tr>
    <tr>
    <td>26.2.0</td>
    <td>Y</td>
    <td>Y</td>
    <td>Y</td>
    <td>Y</td>
    <td>Y</td>
  </tr>
</tbody>
</table>

**Table 3** MindSpeed MM and CANN version compatibility

<table style="table-layout: fixed; width: 547px"><colgroup>
<col style="width: 162px">
<col style="width: 91px">
<col style="width: 94px">
<col style="width: 100px">
<col style="width: 100px">
</colgroup>
<thead>
  <tr>
    <th rowspan="3">MindSpeed MM</th>
    <th colspan="5">CANN Version</th>
  </tr>
  <tr>
    <th>8.3.RC1</th>
    <th>8.5.0</th>
    <th>9.0.0</th>
    <th>9.1.X</th>
    <th>9.2.X</th>
  </tr></thead>
<tbody>
  <tr>
    <td>26.0.0</td>
    <td>Y</td>
    <td>Y</td>
    <td>Y</td>
    <td>Y</td>
    <td>Y</td>
  </tr>
  <tr>
    <td>26.1.0</td>
    <td>Y</td>
    <td>Y</td>
    <td>Y</td>
    <td>Y</td>
    <td>Y</td>
  </tr>
    <tr>
    <td>26.2.0</td>
    <td>Y</td>
    <td>Y</td>
    <td>Y</td>
    <td>Y</td>
    <td>Y</td>
  </tr>
</tbody>
</table>

## Version Usage Notes

None

## Update Description

### New Features

|Component|Description|Purpose|
|--|--|--|
|MindSpeed MM|New model|Supports Kimi-K3, GLM5.3 NEXT, and MiniMax M3|

### Removed Features

None

### Interface Change Description

None

### Resolved Issues

None

### Known Issues

None

## Upgrade Impact

### Impact on the Current System During the Upgrade

- Impact on services

    Service interruption occurs during the software version upgrade.

- Impact on network communication

    No impact on communication.

### Impact on the Current System After the Upgrade

None

## Related Documents

|Document Name|Introduction|Update Description|
|--|--|--|
|[MindSpeed MM Installation Guide](guides/installation/install_guide.md)|Guides users to install MindSpeed MM based on PyTorch on NPUs. It covers hardware and operating system compatibility, driver, firmware, and CANN base software installation, as well as the complete installation process under the PyTorch framework, helping users quickly set up a multimodal model training environment.|-|
|[MindSpeed MM Quick Start (Based on Megatron Training Backend)](guides/practices/quickstart.md)|Using Wan2.2 and Qwen2.5-VL as examples, guides developers to complete fine-tuning tasks based on the Megatron training backend, helping users quickly get started with multimodal model training.|-|
|[MindSpeed MM Quick Start (Based on FSDP2 Training Backend)](guides/practices/quickstart_fsdp2.md)|Using Qwen3-VL-30B as an example, guides developers to complete fine-tuning tasks based on the FSDP2 training backend, helping users quickly get started with multimodal model training.|-|

## Virus Scan and Vulnerability Patching List

### Virus Scan Result

|Antivirus Software Name|Antivirus Software Version|Virus Database Version|Scan Time|Scan Result|
|---|---|---|---|---|
|QiAnXin|8.0.5.5260|2026-09-27 08:00:00.0|2026-09-28|Virus-free and malware-free|
|Kaspersky|12.0.0.6672|2026-09-28 10:09:00|2026-09-28|Virus-free and malware-free|
|Bitdefender|7.5.1.200224|7.101487|2026-09-28|Virus-free and malware-free|

### Vulnerability Patch List

None

## Revision History

|Document Version|Release Date|Change Description|
|--|--|--|
|01|2026-10-15|First official release|
