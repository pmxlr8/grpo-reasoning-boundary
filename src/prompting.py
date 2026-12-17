"""The one fixed prompt used for training and evaluation in every condition.

It is the zero-shot 'working' prompt from our Project 2 entry. Only the expression changes.
"""

SYSTEM = ('Solve the arithmetic expression. Write the equations step by step. '
          'For a two-digit multiplier, work with its tens and ones digits separately. '
          'End with a separate line FINAL: followed by the integer answer.')


def messages(expression):
    return [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': expression}]


def render(tok, expression):
    return tok.apply_chat_template(messages(expression), tokenize=False, add_generation_prompt=True)
