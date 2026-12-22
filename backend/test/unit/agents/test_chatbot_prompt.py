"""覆盖 Chatbot 系统提示词中的 Workdir 可见性与默认写入边界声明。"""
from types import SimpleNamespace

from copiaclaw.agents.buildin.chatbot.prompt import build_prompt_with_context


def test_chatbot_prompt_declares_workspace_visibility_and_default_write_boundary():
    """构造仅提供 Workdir 与空系统提示的上下文，断言提示词声明可读取其他 Project 参考、默认写入限制在当前 Workdir、暴露个人 Skill 路径，且不包含 html:preview 指令。"""
    prompt = build_prompt_with_context(
        SimpleNamespace(
            workdir_path="/home/gem/user-data/projects/11111111-1111-4111-8111-111111111111",
            system_prompt="",
        )
    )

    assert "可以读取其他 Project 目录作为参考" in prompt
    assert "未经用户明确要求，不得在当前 Project Workdir 之外" in prompt
    assert "/home/gem/user-data/agents/skills/" in prompt
    assert "html:preview" not in prompt
