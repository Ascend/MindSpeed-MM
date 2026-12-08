# Agentic SFT

## Feature Overview

Agentic SFT is a training method for multimodal models with tool call capabilities. Under the FSDP2 framework, this feature enables models to learn how to understand user intent, invoke external tools, and process results returned by tools, thereby achieving more intelligent multi-turn conversational interaction.

## Features

- Supports training on multi-turn conversation data containing tool calls (`tool_call`) and tool responses (`tool_response`).
- Supports injecting tool definitions (`tools schema`) into the system prompt, enabling a model to understand the available tool capabilities.
- Supports joint training of multimodal data (images, videos, audio) with tool calls.
- Enabled through `formatting: multimodal_tool`; compatible with the existing FSDP2 training workflow.

## Data Format

### Data Structure

Agentic SFT data uses the JSON format, and each data record contains the following key fields:

```json
{
    "messages": [
        {"role": "system", "content": "System prompt content"},
        {"role": "user", "content": "User input"},
        {"role": "assistant", "content": "Assistant reply"},
        {"role": "user", "content": "User input"},
        {"role": "tool_call", "content": "Tool call request"},
        {"role": "tool_response", "content": "Tool-returned result"},
        {"role": "assistant", "content": "Assistant reply based on the tool result"}
    ],
    "audios": "Audio file path (optional)",
    "images": "Image file path (optional)",
    "videos": "Video file path (optional)",
    "tools": ["Tool definition list (optional)"]
}
```

### `messages` Details

`messages` is the core field and contains the complete conversation history. Each message object contains two properties: `role` and `content`:

| Role | Meaning | Description |
|---------|------|------|
| `system` | System prompt | Defines the assistant's role and behavior guidelines, usually placed first in `messages` |
| `user` | User input | The user's question or request |
| `assistant` | Assistant reply | The model's reply  |
| `tool_call` | Tool call | A tool call request initiated by a model, using a special format |
| `tool_response` | Tool response | The result returned by an external tool |

### Data Organization and Loss Computation Rules

The framework performs even/odd pairing on `messages` by the 0/1 index. After the first `system` message is removed, the remaining messages are numbered `messages[0]`, `messages[1]`,...
and are grouped in pairs as `(messages[0], messages[1])`, `(messages[2], messages[3])`, and so on. Under the default configuration
(`train_on_prompt: false`, `mask_history: false`):

| Index | Allowed roles | Label handling |
| --- | --- | --- |
| Even index (0, 2, 4,...) | `user`, `tool_response` | Used as context; all labels are set to `-100` and excluded from the loss |
| Odd index (1, 3, 5,...) | `assistant`, `tool_call` | Used as training targets and included in loss computation |

Therefore, the data must satisfy the following requirements:

1. After the first `system` message is removed, the number of `messages` is even and the last one is `assistant`;
2. Even indexes are `user` or `tool_response`, and odd indexes are `assistant` or `tool_call`.
3. Each `tool_call` is immediately followed by a `tool_response`, forming
   an alternating chain of `user → tool_call → tool_response → tool_call → tool_response → … → assistant`.

## Example

```json
{
    "messages": [
        {
            "role": "system",
            "content": "You are a professional and efficient AI customer service agent. The current time of this conversation is: 2024-06-15 14:30:00 (today is Saturday)."
        },
        {
            "role": "user",
            "content": "Hello, are you there?<audio>"
        },
        {
            "role": "assistant",
            "content": "Hello, may I ask if this is Ms. Du?"
        },
        {
            "role": "user",
            "content": "Hello, yes, I am Ms. Du."
        },
        {
            "role": "assistant",
            "content": "Ms. Du, thank you for confirming. I am a staff member of the Center for Disease Control and Prevention. We noticed that you have not yet received the new influenza vaccine. For your health and public health safety, we recommend that you get vaccinated as soon as possible."
        },
        {
            "role": "user",
            "content": "I am in good health right now and do not want to get vaccinated for the time being."
        },
        {
            "role": "assistant",
            "content": "I understand your concern, but vaccination can not only effectively prevent infection but also protect the health of you and the people around you. Especially in the current epidemic situation, vaccination is very important."
        },
        {
            "role": "user",
            "content": "I am worried about adverse reactions after vaccination. Is it really safe?"
        },
        {
            "role": "assistant",
            "content": "Your concern is understandable. The new influenza vaccine has passed strict safety tests and has high safety. There may be mild discomfort after vaccination, but most people get through it smoothly. In addition, after vaccination we will ask you to stay for observation for 30 minutes to ensure that any adverse reactions are handled in time."
        },
        {
            "role": "user",
            "content": "All right, hearing what you said, I agree to get vaccinated."
        },
        {
            "role": "assistant",
            "content": "Thank you very much for your understanding and support. Our vaccination hours are Monday to Saturday, from 9:00 a.m. to 12:00 p.m. and from 2:00 p.m. to 9:00 p.m. You can choose a convenient time to come for vaccination."
        },
        {
            "role": "user",
            "content": "Then can I choose Wednesday at 3:00 p.m.?"
        },
        {
            "role": "tool_call",
            "content": "<tool_call>\n{\"name\": \"register_vaccine_appointment\", \"arguments\": {\"appointment_time\": \"Wednesday at 3:00 p.m.\"}}\n</tool_call>"
        },
        {
            "role": "tool_response",
            "content": "{\"status\": \"success\", \"message\": \"Appointment booked successfully\"}"
        },
        {
            "role": "assistant",
            "content": "All right, your vaccination appointment for Wednesday at 3:00 p.m. has been registered. Please bring a valid ID and go to the designated vaccination site on time. Thank you for your support for epidemic prevention and control."
        },
        {
            "role": "user",
            "content": "Thank you for your hard work."
        },
        {
            "role": "assistant",
            "content": "You are welcome. It is our duty. Wish you good health and goodbye.",
            "id": "customer_service.polite_ending"
        }
    ],
    "audios": "/speeches/7_Katerina.wav",
    "tools": [
        "{\"type\": \"function\", \"function\": {\"name\": \"register_vaccine_appointment\", \"description\": \"Register the user's vaccination appointment\", \"parameters\": {\"type\": \"object\", \"properties\": {\"appointment_time\": {\"type\": \"string\", \"description\": \"The vaccination time selected by the user\"}}, \"required\": [\"appointment_time\"]}}}"
    ]
}
```

### Variant with Model Output Before `tool_call`

In the original example, the content of `tool_call` starts directly with the tool call block. If you want the model to output a piece of natural language analysis before calling the tool,
just write this analysis at the beginning of the content of **the same `tool_call` message**. Do not add a new `assistant` message.

```json
{"role": "tool_call", "content": "Let me first check the available appointment times for you.\n\n<tool_call>\n{\"name\": \"register_vaccine_appointment\", \"arguments\": {\"appointment_time\": \"Wednesday at 3:00 p.m.\"}}\n</tool_call>"}
```

## Configuration

### Data Configuration

In the configuration file, set `formatting` to `multimodal_tool`.

```yaml
data:
  dataset_param:
    attr:
      formatting: multimodal_tool  # Use the multimodal_tool format converter

    basic_parameters:
      template: qwen3_vl_nothink  # nothink template
      enable_thinking: false
```

### Supported Models

Models and templates that currently support Agentic SFT:

| Model | nothink template | think template |
| --- | --- | --- |
| Qwen3.5 | `qwen3_vl_nothink` | `qwen3_vl` |
| Qwen3Omni | `qwen3_omni_nothink` | `qwen3_omni` |

The message role sequence and the 0/1 loss rule are identical for think and nothink; the only difference is controlled by the model template and `enable_thinking`.
To use other templates, refer to the template registration code of `qwen3_vl_nothink` and pass `tool_prompt = StringFormatter(slots=[tools_slot])`.

## Precautions

1. **Data validation**: Before training, ensure that `tool_call` and `tool_response` are correctly paired. Unpaired tool calls will cause the data to be skipped.
2. **Template compatibility**: Qwen3.5 supports `qwen3_vl_nothink` (nothink)/`qwen3_vl` (think); Qwen3Omni supports `qwen3_omni_nothink` (nothink)/`qwen3_omni` (think)
3. **Multimodal support**: Agentic SFT supports joint training with image, video, and audio data, but ensure that the file paths are correct.
4. **Tool definition**: The `tools` field is optional. If you need to inject tool definitions into the system prompt, fill them in according to the specified format.
