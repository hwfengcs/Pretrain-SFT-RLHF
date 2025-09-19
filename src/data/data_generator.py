"""
数据生成器
用于创建模拟的训练数据，包括预训练、SFT、RLHF数据
"""

import json
import random
import os
from typing import List, Dict, Any


class DataGenerator:
    """数据生成器类"""
    
    def __init__(self, seed: int = 42):
        """
        Args:
            seed: 随机种子
        """
        random.seed(seed)
        self.seed = seed
    
    def generate_pretrain_data(self, num_samples: int = 1000, 
                              save_path: str = "data/processed/pretrain_data.txt") -> List[str]:
        """
        生成预训练数据（简单的文本数据）
        Args:
            num_samples: 样本数量
            save_path: 保存路径
        Returns:
            文本列表
        """
        print(f"生成 {num_samples} 个预训练样本...")
        
        # 简单的模板和词汇
        templates = [
            "今天天气很{weather}，我感到很{feeling}。",
            "我喜欢{activity}，因为它让我{feeling}。",
            "在{place}里，我看到了{object}。",
            "学习{subject}是一件{feeling}的事情。",
            "当我{action}的时候，我会想到{thought}。",
            "这个{object}看起来很{appearance}。",
            "我的朋友{name}喜欢{activity}。",
            "昨天我去了{place}，遇到了{event}。",
            "读书可以让人{benefit}，所以我经常{action}。",
            "音乐让我感到{feeling}，特别是{music_type}。"
        ]
        
        # 词汇库
        vocab = {
            'weather': ['好', '不错', '糟糕', '阴沉', '晴朗', '多云'],
            'feeling': ['开心', '难过', '兴奋', '平静', '紧张', '放松', '满足', '困惑'],
            'activity': ['读书', '运动', '画画', '唱歌', '跳舞', '写作', '思考', '学习'],
            'place': ['公园', '图书馆', '学校', '家', '商店', '博物馆', '咖啡厅', '海边'],
            'object': ['花朵', '小鸟', '书籍', '电脑', '汽车', '房子', '树木', '星星'],
            'subject': ['数学', '语文', '英语', '历史', '科学', '艺术', '音乐', '体育'],
            'action': ['思考', '学习', '工作', '休息', '散步', '阅读', '写字', '画画'],
            'thought': ['未来', '过去', '家人', '朋友', '梦想', '希望', '快乐', '成长'],
            'appearance': ['美丽', '奇特', '有趣', '复杂', '简单', '精致', '粗糙', '光滑'],
            'name': ['小明', '小红', '小李', '小王', '小张', '小刘', '小陈', '小林'],
            'event': ['有趣的事', '意外', '惊喜', '挑战', '机会', '困难', '成功', '失败'],
            'benefit': ['增长知识', '开阔视野', '提高能力', '培养思维', '丰富内心'],
            'music_type': ['古典音乐', '流行音乐', '民族音乐', '摇滚音乐', '轻音乐']
        }
        
        texts = []
        for _ in range(num_samples):
            template = random.choice(templates)
            
            # 填充模板
            text = template
            for key, values in vocab.items():
                if f'{{{key}}}' in text:
                    text = text.replace(f'{{{key}}}', random.choice(values))
            
            texts.append(text)
        
        # 保存数据
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, 'w', encoding='utf-8') as f:
            for text in texts:
                f.write(text + '\n')
        
        print(f"预训练数据已保存到: {save_path}")
        return texts
    
    def generate_sft_data(self, num_samples: int = 500, 
                         save_path: str = "data/processed/sft_data.json") -> List[Dict[str, str]]:
        """
        生成SFT数据（指令-回答对）
        Args:
            num_samples: 样本数量
            save_path: 保存路径
        Returns:
            指令-回答对列表
        """
        print(f"生成 {num_samples} 个SFT样本...")
        
        # 指令模板和回答模板
        instruction_templates = [
            "请解释什么是{concept}",
            "如何{action}？",
            "为什么{question}？",
            "请描述{object}的特点",
            "给我一些关于{topic}的建议",
            "请比较{item1}和{item2}的区别",
            "如何学习{subject}？",
            "请推荐一些{category}",
            "解释{phenomenon}的原因",
            "如何提高{skill}？"
        ]
        
        response_templates = [
            "{concept}是指{definition}。它的主要特点包括{features}。",
            "要{action}，你可以按照以下步骤：1. {step1} 2. {step2} 3. {step3}",
            "{question}的原因主要有：{reason1}，{reason2}，以及{reason3}。",
            "{object}的特点包括：{feature1}、{feature2}和{feature3}。",
            "关于{topic}，我建议：{advice1}，{advice2}，{advice3}。",
            "{item1}和{item2}的主要区别在于：{diff1}，{diff2}，{diff3}。",
            "学习{subject}的方法：{method1}，{method2}，{method3}。",
            "我推荐以下{category}：{rec1}、{rec2}、{rec3}。",
            "{phenomenon}的原因是{cause1}，{cause2}，{cause3}。",
            "提高{skill}的方法：{tip1}，{tip2}，{tip3}。"
        ]
        
        # 词汇库
        vocab = {
            'concept': ['学习', '友谊', '成功', '创新', '合作', '沟通', '领导力', '时间管理'],
            'action': ['学习新技能', '保持健康', '建立人际关系', '管理时间', '解决问题'],
            'question': ['学习很重要', '需要锻炼身体', '要保护环境', '应该读书', '要有目标'],
            'object': ['书籍', '电脑', '手机', '汽车', '房子', '花园', '学校', '图书馆'],
            'topic': ['学习', '健康', '工作', '人际关系', '时间管理', '个人成长'],
            'item1': ['苹果', '书籍', '电脑', '汽车', '城市', '夏天'],
            'item2': ['橙子', '电影', '手机', '自行车', '乡村', '冬天'],
            'subject': ['数学', '英语', '编程', '绘画', '音乐', '写作'],
            'category': ['书籍', '电影', '音乐', '运动', '食物', '旅游地点'],
            'phenomenon': ['下雨', '日出', '季节变化', '植物生长', '学习进步'],
            'skill': ['记忆力', '专注力', '沟通能力', '学习效率', '创造力']
        }
        
        data = []
        for _ in range(num_samples):
            # 选择模板
            inst_template = random.choice(instruction_templates)
            resp_template = random.choice(response_templates)
            
            # 填充指令
            instruction = inst_template
            response = resp_template
            
            # 为指令和回答填充相同的关键词
            shared_keys = set()
            for key in vocab.keys():
                if f'{{{key}}}' in instruction:
                    value = random.choice(vocab[key])
                    instruction = instruction.replace(f'{{{key}}}', value)
                    response = response.replace(f'{{{key}}}', value)
                    shared_keys.add(key)
            
            # 为回答填充其他词汇
            response_vocab = {
                'definition': ['一种重要的能力', '一个基本概念', '一种生活方式', '一个重要原则'],
                'features': ['持续性、系统性、目标性', '互动性、支持性、信任性', '创新性、实用性、可持续性'],
                'step1': ['制定计划', '设定目标', '收集信息', '分析现状'],
                'step2': ['开始行动', '寻找资源', '建立习惯', '持续练习'],
                'step3': ['评估效果', '调整方法', '坚持不懈', '总结经验'],
                'reason1': ['提高能力', '增长知识', '培养习惯', '建立信心'],
                'reason2': ['开阔视野', '锻炼思维', '增强体质', '改善生活'],
                'reason3': ['实现目标', '获得成就', '帮助他人', '创造价值'],
                'feature1': ['实用性强', '设计精美', '功能丰富', '质量可靠'],
                'feature2': ['易于使用', '价格合理', '维护简单', '效果显著'],
                'feature3': ['适应性好', '创新性强', '环保节能', '安全可靠'],
                'advice1': ['制定明确目标', '保持积极态度', '寻求专业指导', '建立良好习惯'],
                'advice2': ['持续学习提升', '注重实践应用', '加强交流合作', '定期反思总结'],
                'advice3': ['保持耐心坚持', '灵活调整方法', '寻找支持帮助', '享受过程乐趣'],
                'diff1': ['功能不同', '用途不同', '特点不同', '价值不同'],
                'diff2': ['适用场景不同', '使用方法不同', '效果不同', '成本不同'],
                'diff3': ['优缺点不同', '发展前景不同', '影响范围不同', '重要程度不同'],
                'method1': ['理论学习', '实践练习', '交流讨论', '反复复习'],
                'method2': ['寻找资源', '制定计划', '设定目标', '建立兴趣'],
                'method3': ['持续坚持', '及时反馈', '总结经验', '不断改进'],
                'rec1': ['经典作品', '热门选择', '专业推荐', '口碑良好'],
                'rec2': ['创新内容', '实用价值', '教育意义', '娱乐性强'],
                'rec3': ['适合初学者', '深度内容', '综合性强', '性价比高'],
                'cause1': ['自然规律', '环境因素', '人为影响', '历史原因'],
                'cause2': ['科学原理', '社会发展', '技术进步', '文化传承'],
                'cause3': ['个人选择', '集体行为', '政策影响', '时代变迁'],
                'tip1': ['多练习', '多思考', '多交流', '多总结'],
                'tip2': ['保持专注', '设定目标', '寻求反馈', '持续改进'],
                'tip3': ['学习方法', '时间管理', '心态调整', '环境优化']
            }
            
            # 填充回答中的其他词汇
            for key, values in response_vocab.items():
                if f'{{{key}}}' in response:
                    response = response.replace(f'{{{key}}}', random.choice(values))
            
            data.append({
                'instruction': instruction,
                'response': response
            })
        
        # 保存数据
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        print(f"SFT数据已保存到: {save_path}")
        return data

    def generate_preference_data(self, num_samples: int = 300,
                               save_path: str = "data/processed/preference_data.json") -> List[Dict[str, str]]:
        """
        生成偏好数据（用于奖励模型训练）
        Args:
            num_samples: 样本数量
            save_path: 保存路径
        Returns:
            偏好数据列表
        """
        print(f"生成 {num_samples} 个偏好样本...")

        # 提示模板
        prompts = [
            "请解释什么是{concept}？",
            "如何{action}？",
            "为什么{question}？",
            "请给我一些关于{topic}的建议。",
            "请比较{item1}和{item2}。",
            "如何学习{subject}？",
            "请推荐一些{category}。",
            "解释{phenomenon}的原因。",
            "如何提高{skill}？",
            "请描述{object}的特点。"
        ]

        # 好的回答模板
        good_responses = [
            "{concept}是{definition}。它具有以下重要特点：{detailed_features}。在实际应用中，{application}。",
            "要{action}，建议按照以下步骤：1. {detailed_step1} 2. {detailed_step2} 3. {detailed_step3}。需要注意的是，{important_note}。",
            "{question}主要是因为：{detailed_reason1}，{detailed_reason2}，以及{detailed_reason3}。这些因素相互作用，形成了{conclusion}。",
            "关于{topic}，我提供以下详细建议：{comprehensive_advice1}；{comprehensive_advice2}；{comprehensive_advice3}。",
            "{item1}和{item2}的区别主要体现在：{detailed_diff1}；{detailed_diff2}；{detailed_diff3}。选择时应考虑{consideration}。"
        ]

        # 差的回答模板
        bad_responses = [
            "{concept}就是{simple_definition}。",
            "要{action}，你就{simple_action}就行了。",
            "{question}是因为{simple_reason}。",
            "关于{topic}，我觉得{simple_advice}。",
            "{item1}和{item2}不一样。"
        ]

        # 词汇库
        vocab = {
            'concept': ['学习', '友谊', '成功', '创新', '合作', '沟通'],
            'action': ['学习新技能', '保持健康', '建立人际关系', '管理时间'],
            'question': ['学习很重要', '需要锻炼身体', '要保护环境', '应该读书'],
            'topic': ['学习', '健康', '工作', '人际关系', '时间管理'],
            'item1': ['苹果', '书籍', '电脑', '汽车'],
            'item2': ['橙子', '电影', '手机', '自行车'],
            'subject': ['数学', '英语', '编程', '绘画'],
            'category': ['书籍', '电影', '音乐', '运动'],
            'phenomenon': ['下雨', '日出', '季节变化', '植物生长'],
            'skill': ['记忆力', '专注力', '沟通能力', '学习效率'],
            'object': ['书籍', '电脑', '手机', '汽车']
        }

        # 详细词汇（用于好的回答）
        detailed_vocab = {
            'definition': ['一种重要的人生能力和素质', '一个复杂而多维的概念', '一种持续发展的过程'],
            'detailed_features': ['系统性强、目标明确、方法科学', '互动性好、支持性强、信任度高', '创新性突出、实用性强、可持续发展'],
            'application': ['可以帮助我们更好地实现个人目标', '在日常生活中发挥重要作用', '对个人和社会发展都有积极意义'],
            'detailed_step1': ['制定详细的计划和明确的目标', '深入分析现状和需求', '收集相关信息和资源'],
            'detailed_step2': ['采取系统性的行动措施', '建立良好的习惯和规律', '持续不断地练习和改进'],
            'detailed_step3': ['定期评估效果和调整策略', '总结经验教训并分享心得', '保持长期的坚持和耐心'],
            'important_note': ['过程中要保持耐心和坚持', '需要根据实际情况灵活调整', '要寻求他人的支持和帮助'],
            'detailed_reason1': ['这是人类发展的基本需求', '符合自然规律和科学原理', '有助于个人能力的提升'],
            'detailed_reason2': ['社会发展的必然要求', '历史经验的重要总结', '现代生活的客观需要'],
            'detailed_reason3': ['个人成长的内在动力', '环境变化的外在压力', '文化传承的重要体现'],
            'conclusion': ['一个复杂而重要的现象', '值得我们深入思考的问题', '需要综合考虑的因素'],
            'comprehensive_advice1': ['建立系统的学习计划，设定明确的短期和长期目标', '培养良好的生活习惯，保持身心健康', '积极主动地寻求学习机会和成长空间'],
            'comprehensive_advice2': ['加强与他人的交流合作，建立良好的人际关系网络', '持续关注行业发展趋势，不断更新知识和技能', '保持开放的心态，勇于接受挑战和变化'],
            'comprehensive_advice3': ['定期反思总结经验，及时调整方法和策略', '寻找专业的指导和支持，避免走弯路', '保持积极乐观的态度，享受成长过程的乐趣'],
            'detailed_diff1': ['功能和用途存在本质差异', '设计理念和目标用户不同', '技术实现和性能表现有区别'],
            'detailed_diff2': ['适用场景和使用方法各有特点', '成本投入和维护要求不一样', '学习难度和上手门槛存在差异'],
            'detailed_diff3': ['发展前景和市场潜力不同', '对用户的价值和意义各异', '在整体生态中的地位和作用有别'],
            'consideration': ['个人需求和实际情况', '预算限制和性价比', '长期发展和未来规划']
        }

        # 简单词汇（用于差的回答）
        simple_vocab = {
            'simple_definition': ['一个概念', '很重要的东西', '大家都知道的'],
            'simple_action': ['多练习', '努力一点', '按照方法做'],
            'simple_reason': ['就是这样', '大家都这么说', '很明显'],
            'simple_advice': ['要努力', '多学习', '坚持就好']
        }

        data = []
        for _ in range(num_samples):
            # 选择提示
            prompt = random.choice(prompts)

            # 填充提示
            for key, values in vocab.items():
                if f'{{{key}}}' in prompt:
                    prompt = prompt.replace(f'{{{key}}}', random.choice(values))

            # 生成好的回答
            good_template = random.choice(good_responses)
            chosen = good_template

            # 填充好的回答
            for key, values in detailed_vocab.items():
                if f'{{{key}}}' in chosen:
                    chosen = chosen.replace(f'{{{key}}}', random.choice(values))

            # 生成差的回答
            bad_template = random.choice(bad_responses)
            rejected = bad_template

            # 填充差的回答
            for key, values in simple_vocab.items():
                if f'{{{key}}}' in rejected:
                    rejected = rejected.replace(f'{{{key}}}', random.choice(values))

            # 填充共同的词汇
            for key, values in vocab.items():
                value = random.choice(values)
                chosen = chosen.replace(f'{{{key}}}', value)
                rejected = rejected.replace(f'{{{key}}}', value)

            data.append({
                'prompt': prompt,
                'chosen': chosen,
                'rejected': rejected
            })

        # 保存数据
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        print(f"偏好数据已保存到: {save_path}")
        return data

    def generate_ppo_prompts(self, num_samples: int = 200,
                           save_path: str = "data/processed/ppo_prompts.txt") -> List[str]:
        """
        生成PPO训练用的提示
        Args:
            num_samples: 样本数量
            save_path: 保存路径
        Returns:
            提示列表
        """
        print(f"生成 {num_samples} 个PPO提示...")

        prompt_templates = [
            "请解释{concept}的重要性。",
            "如何在日常生活中{action}？",
            "为什么{question}对个人发展很重要？",
            "请分享一些关于{topic}的实用建议。",
            "如何平衡{aspect1}和{aspect2}？",
            "在{situation}中，应该如何{response}？",
            "请描述{skill}的学习方法。",
            "如何克服{challenge}？",
            "请推荐一些提高{ability}的方法。",
            "在{context}中，{question}？"
        ]

        vocab = {
            'concept': ['时间管理', '有效沟通', '终身学习', '团队合作', '创新思维', '情绪管理'],
            'action': ['保持健康', '提高效率', '建立人脉', '学习新技能', '管理压力', '培养兴趣'],
            'question': ['持续学习', '保持好奇心', '建立目标', '培养耐心', '保持专注', '追求卓越'],
            'topic': ['职业发展', '个人成长', '人际关系', '学习方法', '生活平衡', '目标设定'],
            'aspect1': ['工作', '学习', '家庭', '健康', '兴趣'],
            'aspect2': ['生活', '娱乐', '事业', '社交', '休息'],
            'situation': ['工作压力大', '学习遇到困难', '人际关系复杂', '时间不够用', '目标不明确'],
            'response': ['应对', '处理', '解决', '改善', '调整'],
            'skill': ['沟通技巧', '学习能力', '领导力', '创造力', '分析能力'],
            'challenge': ['拖延症', '注意力不集中', '缺乏动力', '害怕失败', '完美主义'],
            'ability': ['记忆力', '专注力', '执行力', '创新能力', '适应能力'],
            'context': ['职场环境', '学习过程', '人际交往', '个人发展', '团队合作'],
        }

        prompts = []
        for _ in range(num_samples):
            template = random.choice(prompt_templates)

            # 填充模板
            prompt = template
            for key, values in vocab.items():
                if f'{{{key}}}' in prompt:
                    prompt = prompt.replace(f'{{{key}}}', random.choice(values))

            prompts.append(prompt)

        # 保存数据
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, 'w', encoding='utf-8') as f:
            for prompt in prompts:
                f.write(prompt + '\n')

        print(f"PPO提示已保存到: {save_path}")
        return prompts

    def generate_all_data(self):
        """生成所有类型的训练数据"""
        print("开始生成所有训练数据...")

        # 生成预训练数据
        self.generate_pretrain_data(num_samples=2000)

        # 生成SFT数据
        self.generate_sft_data(num_samples=800)

        # 生成偏好数据
        self.generate_preference_data(num_samples=400)

        # 生成PPO提示
        self.generate_ppo_prompts(num_samples=300)

        print("所有训练数据生成完成！")


if __name__ == "__main__":
    # 创建数据生成器并生成所有数据
    generator = DataGenerator(seed=42)
    generator.generate_all_data()
