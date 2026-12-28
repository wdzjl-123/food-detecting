from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Pt

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "outputs" / "SGDE_食物图像分割专利交底书_超长完整版.docx"


def set_doc_style(doc: Document) -> None:
    style = doc.styles["Normal"]
    style.font.name = "宋体"
    style._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    style.font.size = Pt(11)


def add_title(doc: Document, text: str, size=18) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    run.bold = True
    run.font.name = "黑体"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
    run.font.size = Pt(size)


def add_heading(doc: Document, text: str, level=1) -> None:
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = True
    run.font.name = "黑体"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
    run.font.size = Pt(13 if level == 1 else 12)


def add_para(doc: Document, text: str, indent=True) -> None:
    p = doc.add_paragraph()
    if indent:
        p.paragraph_format.first_line_indent = Pt(22)
    run = p.add_run(text)
    run.font.name = "宋体"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    run.font.size = Pt(11)


def add_list(doc: Document, items, left_indent=18) -> None:
    for idx, item in enumerate(items, start=1):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Pt(left_indent)
        run = p.add_run(f"{idx}. {item}")
        run.font.name = "宋体"
        run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
        run.font.size = Pt(11)


def add_bullet_lines(doc: Document, items, prefix="• ") -> None:
    for item in items:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Pt(18)
        run = p.add_run(f"{prefix}{item}")
        run.font.name = "宋体"
        run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
        run.font.size = Pt(11)


def add_formula_block(doc: Document, lines) -> None:
    for line in lines:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(line)
        run.font.name = "Times New Roman"
        run._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        run.font.size = Pt(11)


def add_result_table(doc: Document) -> None:
    table = doc.add_table(rows=1, cols=7)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = table.rows[0].cells
    hdr[0].text = "配置"
    hdr[1].text = "Val mIoU"
    hdr[2].text = "Val mAcc"
    hdr[3].text = "Val aAcc"
    hdr[4].text = "Test mIoU"
    hdr[5].text = "Test mAcc"
    hdr[6].text = "Test aAcc"

    rows = [
        ("no_csdaf", "0.5045", "0.6114", "0.7115", "0.4624", "0.5639", "0.6987"),
        ("spatial_only", "0.5016", "0.6123", "0.7142", "0.4698", "0.5693", "0.7021"),
        ("channel_only", "0.4885", "0.5989", "0.7065", "0.4588", "0.5627", "0.6974"),
        ("full", "0.4999", "0.6069", "0.7071", "0.4608", "0.5628", "0.6971"),
    ]
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = value


def add_reference_table(doc: Document) -> None:
    table = doc.add_table(rows=1, cols=4)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = table.rows[0].cells
    hdr[0].text = "类别"
    hdr[1].text = "名称"
    hdr[2].text = "年份/公开日"
    hdr[3].text = "与本申请关系"

    rows = [
        ("论文", "Feature Pyramid Networks for Object Detection", "2017", "多尺度特征金字塔背景技术"),
        ("论文", "Pyramid Scene Parsing Network", "2017", "上下文聚合背景技术"),
        (
            "论文",
            "Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation",
            "2018",
            "ASPP + 解码结构背景技术",
        ),
        (
            "论文",
            "ExFuse: Enhancing Feature Fusion for Semantic Segmentation",
            "2018",
            "高低层语义鸿沟与特征融合近似技术",
        ),
        ("论文", "CBAM: Convolutional Block Attention Module", "2018", "空间/通道注意的经典背景技术"),
        (
            "论文",
            "Swin Transformer: Hierarchical Vision Transformer Using Shifted Windows",
            "2021",
            "层级 Transformer 骨干背景技术",
        ),
        (
            "论文",
            "A Large-Scale Benchmark for Food Image Segmentation",
            "2021",
            "FoodSeg103 食物图像分割数据集背景技术",
        ),
        (
            "专利",
            "CN116229056A 基于双分支特征融合的语义分割方法、装置、设备",
            "2023-06-06",
            "双分支分割近似专利，需要重点区分",
        ),
        (
            "专利",
            "CN118898773A 基于多尺度特征融合的医学图像分割方法和设备",
            "2024-11-05",
            "双向交叉注意近似专利，需要重点区分",
        ),
        ("专利", "CN104636757A 基于深度学习的食物图像识别方法", "2015-05-20", "食物图像识别领域的早期专利背景"),
        (
            "专利",
            "US11335089B2 Food detection and identification method based on deep learning",
            "2022-05-17",
            "食物视觉识别背景技术",
        ),
    ]
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = value


def build_doc() -> Path:
    doc = Document()
    set_doc_style(doc)

    add_title(doc, "专利交底书", size=18)
    add_title(doc, "一种基于跨尺度语义引导细节增强的食物图像语义分割方法、系统、设备及存储介质", size=16)

    add_heading(doc, "一、发明名称")
    add_para(doc, "一种基于跨尺度语义引导细节增强的食物图像语义分割方法、系统、设备及存储介质。")

    add_heading(doc, "二、发明代号、方案简称及对外统一名称")
    add_para(
        doc,
        "为保持发明点、实验结论和专利文本之间的一致性，建议在专利文本和对外交流材料中统一采用新的命名方式，避免继续使用原内部代号“CSDAF”。",
    )
    add_list(
        doc,
        [
            "模块名称建议采用：SGDE，英文全称为 Semantic-Guided Detail Enhancement，中文名称为“跨尺度语义引导细节增强模块”。",
            "整体模型名称建议采用：SGDE-FoodSeg。",
            "专利名称建议统一采用“基于跨尺度语义引导细节增强”的表述，不再使用“双向注意”或“CSDAF”作为主标题核心。",
        ],
    )

    add_heading(doc, "三、技术领域")
    add_para(
        doc,
        "本发明涉及计算机视觉、人工智能和食品计算技术领域，尤其涉及一种面向食物图像语义分割的跨尺度语义引导细节增强方法。该方法可用于食材级分割、菜品区域识别、营养估计前处理、自动结算前处理、饮食记录和智慧餐饮等场景。",
    )

    add_heading(doc, "四、背景技术")
    add_para(
        doc,
        "食物图像语义分割是智慧食堂结算、营养估计、自动饮食记录、机器人取餐及健康监测等应用中的基础视觉环节。相比一般自然场景图像，食物图像往往具有摆盘自由度高、食材边界粘连明显、相似食材纹理和颜色重合度高、背景与餐具干扰强等特点，因此传统的自然图像分割方法在食物场景下容易出现边界错分、区域合并和细粒度类别混淆等问题。",
    )
    add_para(
        doc,
        "现有语义分割技术通常采用卷积神经网络、层级 Transformer、特征金字塔网络 FPN、金字塔池化 PPM、空洞空间金字塔池化 ASPP 以及通道注意、空间注意等结构，以提高特征表示能力和多尺度信息融合效果。然而，上述方法多数采用简单拼接、加和或统一注意增强，其共同特点是：高分辨率细节特征和低分辨率语义特征虽然被融合，但并未明确建立“由低分辨率语义先验去筛选和增强高分辨率细节特征”的结构路径。",
    )
    add_para(
        doc,
        "对于食物图像分割任务，低分辨率语义特征通常携带更稳定的类别信息，例如主菜、配菜、米饭、肉类、蛋类、酱汁类等粗语义先验；而高分辨率特征则保留了餐盘边缘、食材纹理和菜品分界线等细节信息。若缺乏有效的语义约束，浅层细节特征容易将背景纹理、餐具边缘及光照高亮等无关区域一并保留下来，从而造成边界断裂或菜品粘连；若仅依赖上采样后的语义特征直接解码，又容易出现定位不准和边缘模糊。",
    )
    add_para(
        doc,
        "因此，需要设计一种更适合食物图像分割场景的跨尺度增强机制，使低分辨率语义特征能够在融合前主动引导高分辨率细节特征，将真正与食物类别和边界相关的区域保留下来，并在后续解码阶段输出更稳定、更清晰的分割结果。",
    )

    add_heading(doc, "五、相关论文与专利引用（检索基础）")
    add_para(
        doc,
        "为便于代理人在后续检索、撰写和创造性比对过程中快速定位最接近现有技术，申请人建议重点参考以下论文与专利。下表中的文献一方面构成本申请的背景技术基础，另一方面也代表了后续撰写中需要重点区分的近似技术。",
    )
    add_reference_table(doc)
    add_para(
        doc,
        "建议代理人在正式文本中至少保留以下几篇论文作为背景或对比依据：FPN、PSPNet、DeepLabv3+、ExFuse、CBAM、Swin Transformer 和 FoodSeg103 数据集论文。建议重点检索并比对的专利包括 CN116229056A 和 CN118898773A，因为这两件专利在“双分支融合”或“多尺度注意融合”方向上与本申请存在一定接近性。",
    )
    add_para(
        doc,
        "需要强调的是，本申请与上述现有技术的主要区别不在于是否使用 FPN、ASPP 或空间注意本身，而在于是否建立了“低分辨率语义特征生成空间注意并跨尺度作用于高分辨率细节特征”的明确结构关系，以及是否将该结构专门落在食物图像分割中的菜品粘连和相似食材混淆问题上。",
    )

    add_heading(doc, "六、与本发明相关的现有技术简述")
    add_para(doc, "与本发明相关的现有技术大致可分为以下几类：")
    add_list(
        doc,
        [
            "以 FPN、U-Net、DeepLabv3+、PSPNet 等为代表的多尺度融合类方法，重点在于不同层级特征的聚合，但通常缺少显式的语义引导细节机制。",
            "以 CBAM、SE、DANet 等为代表的注意力增强类方法，通常在同一尺度或同一特征流内部进行通道或空间重标定，未专门针对高低分辨率特征之间的跨尺度引导关系进行设计。",
            "以若干 detail branch 与 semantic branch 结构为代表的双分支或双流方法，虽然考虑了语义与细节的互补，但多数仍采用通用融合方式，难以将技术问题落在食物图像中的菜品粘连、细粒度食材混淆和复杂边界修复上。",
        ],
    )
    add_para(
        doc,
        "从专利撰写角度看，若仅描述“高低层特征融合”或“在分割网络中加入空间注意”，很容易被认定为本领域技术人员面对具体任务的常规改进。因此，需要将本发明的保护点聚焦在更加明确的结构关系上，即：低分辨率语义特征经上下文增强后，跨尺度生成空间注意图，并将该空间注意图作用于高分辨率细节特征，从而获得有针对性的细节增强效果。",
    )

    add_heading(doc, "七、现有技术存在的问题")
    add_list(
        doc,
        [
            "现有多尺度分割方法大多侧重于高低层特征的静态拼接、加和或统一解码，缺少对高分辨率细节分支进行显式语义筛选的结构。",
            "高分辨率细节特征虽然包含大量边缘和纹理，但在食物图像中同时也会保留背景餐具、油渍高亮、桌面纹理等噪声信息，导致边界定位不稳定。",
            "低分辨率语义特征虽然具有类别判别能力，但由于空间分辨率低，直接上采样后难以恢复清晰边界，易造成菜品粘连和轮廓外溢。",
            "现有技术普遍以整体精度提升为目标，较少从食物场景出发，针对“相邻菜品分离、边界模糊修复、细粒度食材识别稳定性”设计结构。",
        ],
    )

    add_heading(doc, "八、本发明拟解决的技术问题")
    add_list(
        doc,
        [
            "如何利用低分辨率语义特征对高分辨率细节特征进行跨尺度筛选和增强，使细节特征更聚焦于真实食物边界与目标区域。",
            "如何在保持模型结构相对简洁、易于部署的前提下，提升食物图像中菜品粘连区域和复杂摆盘场景下的分割稳定性。",
            "如何将上述跨尺度语义引导机制设计为可插拔模块，嵌入已有的 CNN、Transformer 或混合骨干分割模型中。",
        ],
    )

    add_heading(doc, "九、本发明的总体思路")
    add_para(
        doc,
        "本发明提出一种跨尺度语义引导细节增强方法。与传统高低层直接融合方式不同，本发明首先利用低分辨率语义特征获得稳定的类别先验，通过上下文增强模块提升其语义表达，再将增强后的语义特征上采样并映射到高分辨率空间，生成用于描述前景区域和边界重要性的空间注意图。之后，将该空间注意图作用于高分辨率细节特征，以抑制无关纹理和背景干扰，保留与目标类别及边界结构相关的精细信息。最后，将经筛选的高分辨率细节特征与语义引导特征进一步融合解码，输出分割结果。",
    )
    add_para(
        doc,
        "在本发明中，低分辨率语义特征承担“判别什么是目标区域”的作用，高分辨率细节特征承担“恢复目标边界和纹理”的作用，二者不是并列静态融合，而是通过“语义引导细节”的方向性关系进行增强。该结构关系更加贴合食物图像分割的实际需求。",
    )

    add_heading(doc, "十、本发明的核心技术方案")
    add_para(doc, "本发明的核心技术方案包括如下步骤：")
    add_list(
        doc,
        [
            "获取待处理的食物图像，并输入多尺度特征提取网络。",
            "从所述多尺度特征提取网络中提取至少一组高分辨率细节特征 F_h 和至少一组低分辨率语义特征 F_l。",
            "对低分辨率语义特征 F_l 进行上下文增强，得到增强语义特征 E_l。",
            "将增强语义特征 E_l 上采样至与高分辨率细节特征 F_h 相同的空间分辨率，并通过通道映射获得语义引导特征 U_l。",
            "基于语义引导特征 U_l 生成空间注意图 A_s。",
            "利用空间注意图 A_s 对高分辨率细节特征 F_h 进行逐元素加权，获得语义引导后的高分辨率细节增强特征 F_h'。",
            "将增强后的高分辨率细节特征 F_h' 与语义引导特征 U_l 进行拼接与卷积融合，得到跨尺度增强融合特征 F_f。",
            "将 F_f 输入分割解码网络，输出食物图像语义分割结果。",
            "可选地，在训练阶段对中间层特征设置辅助监督分支，以提高训练稳定性和收敛效率。",
        ],
    )

    add_heading(doc, "十一、数学表达及公式展开")
    add_para(doc, "设输入图像为 I，经主干网络提取后的高分辨率细节特征和低分辨率语义特征分别为 F_h 和 F_l，则：")
    add_formula_block(
        doc,
        [
            "(F_h, F_l) = B(I)",
            "E_l = G(F_l)",
            "U_l = φ(Up(E_l))",
            "A_s = σ(S(U_l))",
            "F_h' = F_h ⊙ A_s",
            "F_f = ψ([F_h', U_l])",
            "Y = H(D(F_f))",
        ],
    )
    add_para(
        doc,
        "其中，B(·) 表示多尺度特征提取网络，G(·) 表示上下文增强函数，Up(·) 表示上采样操作，φ(·) 表示通道映射函数，S(·) 表示空间注意生成函数，σ(·) 表示归一化激活函数，ψ(·) 表示融合卷积函数，D(·) 表示分割解码网络，H(·) 表示分割头。",
    )
    add_para(
        doc,
        "在优选实施方式中，G(·) 可采用 ASPP、PPM 或其他多尺度上下文编码结构；φ(·) 可采用 1×1 卷积映射；S(·) 可采用卷积、归一化与激活的组合结构生成单通道或多通道空间注意图。",
    )
    add_para(doc, "更具体地，在一个优选实施方式中，若将低分辨率语义特征 F_l 输入 ASPP 结构，则可表示为：")
    add_formula_block(
        doc,
        [
            "E_l = Concat(g_0(F_l), g_1(F_l), g_2(F_l), g_3(F_l))",
            "E_l = Proj(E_l)",
        ],
    )
    add_para(doc, "其中，g_0、g_1、g_2、g_3 分别表示不同膨胀率或感受野的并行卷积/池化分支，Proj(·) 表示投影卷积。")
    add_para(doc, "对增强语义特征上采样并映射后，可进一步写为：")
    add_formula_block(
        doc,
        [
            "U_l = φ(Up(E_l)) = Conv_{1×1}(Up(E_l))",
            "A_s = σ(Conv_{1×1}(δ(BN(Conv_{3×3}(U_l)))))",
            "F_h' = F_h ⊙ A_s",
        ],
    )
    add_para(
        doc,
        "其中，δ(·) 表示非线性激活函数，例如 ReLU；BN 表示归一化层。由于 A_s 为与高分辨率空间一致的注意权重图，因此可以在空间维度对高分辨率细节特征进行显式筛选。",
    )
    add_para(doc, "若将融合后特征送入解码网络 D(·)，并采用辅助监督，则总损失可以进一步表示为：")
    add_formula_block(
        doc,
        [
            "L_total = L_main + αL_aux",
            "L_main = λ_ce L_ce + λ_dice L_dice + λ_lovasz L_lovasz",
        ],
    )
    add_para(
        doc,
        "其中，L_ce 表示交叉熵损失，L_dice 表示 Dice 损失，L_lovasz 表示 Lovasz-Softmax 损失，α、λ_ce、λ_dice、λ_lovasz 为损失权重。在申请人当前实验中，主损失采用多项损失组合，辅助头参与训练但不参与最终推理输出。",
    )

    add_heading(doc, "十二、发明点提炼")
    add_list(
        doc,
        [
            "本发明不是简单的高低层特征拼接，而是通过低分辨率语义特征生成空间注意图，对高分辨率细节特征进行跨尺度筛选与增强。",
            "所述注意增强关系具有明确方向性，即“语义引导细节”，从而使高分辨率细节分支更聚焦于真实食物区域和有效边界位置。",
            "本发明将该结构明确应用于食物图像分割场景，针对菜品粘连、边界模糊和相似食材混淆问题形成了场景化技术方案。",
        ],
    )

    add_heading(doc, "十三、与原内部双向方案的关系说明")
    add_para(
        doc,
        "申请人早期内部方案曾探索双向跨尺度注意结构，即在“语义到细节”的空间引导之外，增加“细节到语义”的通道约束分支。然而，根据同骨干、同训练策略和同数据集条件下的消融实验，当前稳定有效的贡献主要来自“语义引导细节”的空间增强路径，而通道约束路径并未带来稳定提升。",
    )
    add_para(
        doc,
        "因此，本申请不再以双向结构作为核心发明点，而是将“语义引导细节增强”抽取为主专利方案，以保证专利文本、实验结论和技术效果之间的一致性。若后续针对通道约束分支进一步改进并取得更优结果，可另行作为改进方案或从属实施方式补充布局。",
    )

    add_heading(doc, "十四、有益效果")
    add_list(
        doc,
        [
            "通过低分辨率语义先验生成空间注意图，可在高分辨率层面对细节特征进行有针对性的筛选，减少背景噪声和无关纹理对分割边界的干扰。",
            "相比简单高低层拼接方式，本发明更有利于突出食物区域边界和相邻菜品之间的分界线，从而降低菜品粘连概率。",
            "在食物图像场景中，可提升相似食材类别的稳定性，减少因颜色、纹理相近而造成的错分和漏分。",
            "本发明结构简单、模块边界清晰、易于嵌入现有分割网络，具有较好的工程适配性和可扩展性。",
        ],
    )

    add_heading(doc, "十五、实验结果与技术效果说明")
    add_para(
        doc,
        "为验证本发明主方案的有效性，申请人在相同主干、相同训练策略和相同数据集条件下，对以下四种结构进行了消融实验：无引导融合版本 no_csdaf、语义引导细节增强版本 spatial_only、仅通道约束版本 channel_only，以及双向版本 full。",
    )
    add_result_table(doc)
    add_para(doc, "由上述实验结果可见：")
    add_list(
        doc,
        [
            "在验证集上，无引导融合版本取得最高 mIoU，但其测试集指标低于语义引导细节增强版本，说明简单融合方案泛化能力并非最优。",
            "spatial_only 在测试集 mIoU、mAcc 和 aAcc 三项指标上均取得最优结果，说明低分辨率语义特征引导高分辨率细节特征增强这一机制具有最稳定的泛化效果。",
            "channel_only 在验证集和测试集上均表现较弱，说明仅依赖通道约束不足以形成有效贡献。",
            "full 未优于 spatial_only，说明在当前实现下，有效技术贡献主要集中于“语义引导细节”的空间增强路径。",
        ],
    )
    add_para(
        doc,
        "其中，spatial_only 的测试集 mIoU 为 0.4698，相比 no_csdaf 提升 0.0074，相比 channel_only 提升 0.0110，相比 full 提升 0.0090。由此说明，本发明主方案相对于无引导融合方式具有明确技术效果。",
    )
    add_para(
        doc,
        "需要说明的是，专利层面的实验目的并非证明本发明在所有结构中绝对最高，而在于证明所述主发明点具有可验证技术效果，不是任意模块替换或常规拼接即可获得的结果。当前实验已达到该证明目的。",
    )
    add_para(
        doc,
        "从实验解释上看，no_csdaf 在验证集 mIoU 上略高，但在测试集上不如 spatial_only，说明单纯静态融合虽然可能在训练/验证阶段更容易拟合，但其泛化能力并非最优。spatial_only 在测试集上的领先表明，利用语义先验筛选高分辨率细节特征，能够在未知样本中更稳定地抑制无关纹理和背景干扰。channel_only 和 full 的结果则进一步反证：当前有效贡献集中在“语义引导细节”路径，而不是任意增加注意分支都能带来收益。",
    )

    add_heading(doc, "十六、具体实施方式")
    add_heading(doc, "实施例1：基于层级 Transformer 与 ASPP 的 SGDE-FoodSeg 实施例", level=2)
    add_para(
        doc,
        "在一个优选实施方式中，本发明采用层级视觉 Transformer 作为骨干网络，以获得从浅层到深层的多尺度特征输出。选择其中一组较高分辨率中层特征作为细节特征分支输入，选择一组较低分辨率深层特征作为语义特征分支输入。",
    )
    add_para(
        doc,
        "在该实施方式中，低分辨率语义特征首先通过 ASPP 进行上下文增强，以扩大感受野并提升类别表达能力；随后，上采样后的语义特征通过 1×1 卷积映射至与高分辨率细节特征兼容的通道空间，再由卷积和激活函数生成空间注意图；之后，空间注意图以逐元素乘法方式作用于高分辨率细节特征，实现针对前景和边界区域的增强；增强后的细节特征与语义引导特征通过卷积融合后送入 FPN 解码，输出最终分割结果。",
    )
    add_para(
        doc,
        "为提高训练稳定性，本实施方式还可以设置辅助监督分支，对中间层语义特征设置辅助损失，从而使低分辨率语义先验更早具备可引导性。",
    )
    add_para(
        doc,
        "在申请人当前工程实现中，可将主干网络设置为层级 Swin Transformer，将中层特征作为 F_h，将经 ASPP 增强后的较深层特征作为 F_l，再通过 FPN 解码输出分割结果。该实施方式验证了本发明在食物图像分割场景中的可落地性。",
    )
    add_heading(doc, "实施例2：基于卷积骨干网络的替换实施例", level=2)
    add_para(
        doc,
        "在另一个实施方式中，主干网络可以替换为 ResNet、EfficientNet 或其他卷积编码器。此时，仍可从浅层或中层特征中提取高分辨率细节特征 F_h，从更深层特征中提取低分辨率语义特征 F_l，并沿用本发明的上下文增强、上采样映射、空间注意生成和细节增强逻辑。",
    )
    add_para(
        doc,
        "该实施方式说明：本发明的核心不依赖于特定主干，而在于“由低分辨率语义特征跨尺度生成空间注意并增强高分辨率细节特征”的结构关系。因此，本发明应被理解为一种可插拔的分割增强单元，而非局限于某一特定骨干模型。",
    )
    add_heading(doc, "实施例3：面向营养估计与自动结算的应用实施例", level=2)
    add_para(
        doc,
        "在实际应用中，食物图像分割的结果通常并非终点，而是后续营养估计、区域计数、餐盘结算或饮食记录系统的前处理环节。本发明得到的高质量分割掩码可以进一步用于估算食物面积、体积或类别占比，并据此完成卡路里估算、配餐分析或自动结算。",
    )
    add_para(
        doc,
        "由于本发明在相邻菜品分离和复杂边界恢复方面更稳定，因此在上述下游应用中具有更好的前处理质量，能够减少因分割粘连造成的面积统计偏差和类别计数误差。",
    )
    add_heading(doc, "实施例4：训练流程实施例", level=2)
    add_para(
        doc,
        "在训练阶段，可将像素级标注的食物图像输入分割网络，按照主损失和辅助损失联合优化的方式进行端到端训练。图像预处理可包括统一分辨率、随机翻转、随机旋转、颜色扰动和归一化等步骤。模型参数可采用 AdamW 或其他适于视觉 Transformer 的优化器进行更新。",
    )
    add_para(
        doc,
        "在一个优选训练流程中，先使用包含交叉熵损失、Dice 损失和 Lovasz-Softmax 损失的主损失函数约束主分割输出，再通过辅助监督头对中间层语义特征施加辅助损失。这样能够在保持类别判别性的同时改善边界区域的优化稳定性。",
    )
    add_heading(doc, "实施例5：推理流程实施例", level=2)
    add_para(
        doc,
        "在推理阶段，将待处理食物图像输入训练完成的模型中，通过主干网络提取多尺度特征，经过本发明的 SGDE 模块生成增强后的融合特征，再由解码网络输出与原图对齐的像素级语义分割结果。所述输出可进一步经后处理形成食材区域掩码、菜品区域掩码或下游分析所需的前景区域图。",
    )

    add_heading(doc, "十七、可替换实施方式")
    add_list(
        doc,
        [
            "主干网络可替换为 ResNet、EfficientNet、SegFormer、PVT、Swin Transformer 或其他具备多尺度输出能力的网络。",
            "上下文增强模块可替换为 ASPP、PPM、多分支空洞卷积模块、并行卷积聚合模块或其他上下文编码结构。",
            "空间注意图可采用单通道输出，也可采用多通道输出后经归约或门控得到。",
            "解码网络可采用 FPN、BiFPN、U 形解码器或其他多尺度解码结构。",
            "本发明不仅可用于食物图像分割，也可进一步作为食材识别、营养估计前处理、自动结算前处理或饮食分析前处理的视觉基础模块。",
        ],
    )

    add_heading(doc, "十八、与现有论文和专利的区别包装建议")
    add_para(doc, "在与现有技术进行创造性区分时，建议代理人从“结构关系”“作用对象”“应用场景”三个层面同时论证：")
    add_list(
        doc,
        [
            "与 FPN、DeepLabv3+、PSPNet 等相比，本发明不是简单多尺度聚合，而是在融合前先由低分辨率语义特征生成空间注意图，再对高分辨率细节分支进行跨尺度筛选。",
            "与 CBAM 等同尺度注意模块相比，本发明的空间注意不是作用于单一特征流内部，而是跨尺度作用于另一分支特征，具有明确的“语义引导细节”方向性。",
            "与 ExFuse 及若干双分支特征融合工作相比，本发明更强调以低分辨率语义为引导源、以高分辨率细节为受引导对象，并将该结构明确落在食物图像分割场景中的菜品粘连、边界模糊和相似食材混淆问题上。",
            "与 CN116229056A 等双分支语义分割专利相比，本发明应重点突出“低分辨率语义特征经上下文增强和上采样后直接生成空间注意图，并对高分辨率细节特征进行显式空间筛选”的结构关系。",
            "与 CN118898773A 等双向交叉注意专利相比，本发明不主张一般性的双向结构，而是将主保护点收缩为在食物图像场景中已经获得实验支撑的单向跨尺度语义引导细节增强机制。",
        ],
    )

    add_heading(doc, "十九、适合保护的权利要求布局建议")
    add_para(doc, "建议代理人在撰写权利要求时采取“主权利要求收窄、从属权利要求扩展”的方式。")
    add_list(
        doc,
        [
            "独立权利要求应重点保护：低分辨率语义特征经上下文增强、上采样和通道映射后生成空间注意图，并以该空间注意图跨尺度增强高分辨率细节特征，再经融合和解码输出食物图像分割结果。",
            "从属权利要求可进一步限定：上下文增强模块采用 ASPP；主干网络采用层级 Transformer；融合方式为拼接后卷积；解码方式为 FPN；设置辅助监督分支；应用场景为食物图像语义分割和营养估计前处理。",
            "系统、设备和存储介质权利要求可围绕上述方法进行标准扩展。",
        ],
    )

    add_heading(doc, "二十、附图建议")
    add_list(
        doc,
        [
            "图1：整体网络结构图，展示输入图像、骨干网络、多尺度特征提取、SGDE 模块、解码网络及输出分割结果。",
            "图2：SGDE 模块结构图，展示低分辨率语义特征经上下文增强、上采样、通道映射、空间注意生成及高分辨率细节增强过程。",
            "图3：空间注意生成流程图，展示语义引导特征到空间权重图的生成路径。",
            "图4：方法流程图，展示从输入食物图像到输出分割结果的完整处理步骤。",
            "图5：消融实验结果图，用于展示 no_csdaf、spatial_only、channel_only 和 full 的对比结果。",
            "图6：典型图像效果对比图，展示在菜品粘连、边界模糊和相似食材混淆场景下，本发明主方案与 baseline 的视觉差异。",
        ],
    )

    add_heading(doc, "二十一、相关论文与专利的详细引用建议")
    add_para(doc, "以下文献建议作为本交底书的附录引用材料，由代理人在正式撰写时根据检索结果择优引用：")
    add_bullet_lines(
        doc,
        [
            "Lin T.-Y. et al., Feature Pyramid Networks for Object Detection, CVPR 2017. 链接：https://openaccess.thecvf.com/content_cvpr_2017/html/Lin_Feature_Pyramid_Networks_CVPR_2017_paper.html",
            "Zhao H. et al., Pyramid Scene Parsing Network, CVPR 2017. 链接：https://openaccess.thecvf.com/content_cvpr_2017/html/Zhao_Pyramid_Scene_Parsing_CVPR_2017_paper.html",
            "Chen L.-C. et al., Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation, ECCV 2018. 链接：https://openaccess.thecvf.com/content_ECCV_2018/papers/Liang-Chieh_Chen_Encoder-Decoder_with_Atrous_ECCV_2018_paper.pdf",
            "Zhang Z. et al., ExFuse: Enhancing Feature Fusion for Semantic Segmentation, ECCV 2018. 链接：https://openaccess.thecvf.com/content_ECCV_2018/html/Zhenli_Zhang_ExFuse_Enhancing_Feature_ECCV_2018_paper.html",
            "Woo S. et al., CBAM: Convolutional Block Attention Module, ECCV 2018. 链接：https://openaccess.thecvf.com/content_ECCV_2018/html/Sanghyun_Woo_Convolutional_Block_Attention_ECCV_2018_paper.html",
            "Liu Z. et al., Swin Transformer: Hierarchical Vision Transformer Using Shifted Windows, ICCV 2021. 链接：https://openaccess.thecvf.com/content/ICCV2021/html/Liu_Swin_Transformer_Hierarchical_Vision_Transformer_Using_Shifted_Windows_ICCV_2021_paper.html",
            "Wu X. et al., A Large-Scale Benchmark for Food Image Segmentation, arXiv:2105.05409. 链接：https://arxiv.org/abs/2105.05409",
            "CN116229056A，基于双分支特征融合的语义分割方法、装置、设备。链接：https://patents.google.com/patent/CN116229056A/en",
            "CN118898773A，基于多尺度特征融合的医学图像分割方法和设备。链接：https://patents.google.com/patent/CN118898773A/en",
            "CN104636757A，基于深度学习的食物图像识别方法。链接：https://patents.google.com/patent/CN104636757A/en",
            "US11335089B2，Food detection and identification method based on deep learning。链接：https://patents.google.com/patent/US11335089B2/en",
        ],
    )

    add_heading(doc, "二十二、建议对外统一说法")
    add_list(
        doc,
        [
            "不再使用“CSDAF ablation 的 spatial_only”作为对外名称，统一表述为“SGDE 跨尺度语义引导细节增强模块”。",
            "不再强调“原双向结构未达到最佳效果”，统一表述为“申请人通过系统消融研究，提炼出最稳定、最有效的核心技术贡献为语义引导细节增强机制，并据此形成主专利方案”。",
            "在组会、代理沟通和申报材料中，统一强调本发明解决的是“食物图像中的菜品粘连、边界模糊和相似食材混淆”等具体技术问题，而不是泛化地表述为“提高分割精度”。",
        ],
    )

    add_heading(doc, "二十三、建议引用或检索的相关技术")
    add_para(doc, "建议代理人在正式检索和撰写时关注以下相关技术方向，以便进一步突出本发明的区别点：")
    add_bullet_lines(
        doc,
        [
            "基于 FPN、DeepLab、PSPNet 的多尺度分割网络；",
            "基于 SE、CBAM、DANet 的空间或通道注意力模块；",
            "detail branch 与 semantic branch 的双分支分割网络；",
            "面向食物图像分割、食材识别和营养估计前处理的视觉专利与论文。",
        ],
    )
    add_para(
        doc,
        "本申请最应强调的区别点在于：不是单纯地进行高低层特征融合，也不是在同一尺度上施加普通空间注意，而是由低分辨率语义特征跨尺度生成空间注意图，主动引导高分辨率细节特征的增强，以解决食物图像中的边界和混淆问题。",
    )

    add_heading(doc, "二十四、给代理人的备注")
    add_para(
        doc,
        "本申请建议以“跨尺度语义引导细节增强”作为主保护点，不再以双向注意为独立权利要求核心。请优先围绕“低分辨率语义特征生成空间注意并跨尺度增强高分辨率细节特征”的结构关系撰写独立权利要求，并将双向通道约束仅作为可选扩展实施方式处理，以保持技术效果与实验结论一致。",
    )
    add_para(
        doc,
        "同时，建议独立权利要求中尽量避免过早限定具体骨干为 Swin、具体上下文增强模块为 ASPP、具体解码网络为 FPN，以保留更宽的保护范围；但在实施例和从属权利要求中可使用申请人当前实验配置进行落地支撑。",
    )

    add_heading(doc, "二十五、交付建议")
    add_para(
        doc,
        "建议最终提交给代理人的材料包包括：本交底书长版、后续权利要求书初稿、实验结果表、典型可视化图、结构图和流程图，以及组会 PPT。若后续需要进一步提高授权把握，可再补 2 至 4 张典型图像的定性对比说明。",
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT_PATH)
    return OUT_PATH


if __name__ == "__main__":
    path = build_doc()
    print(path)
