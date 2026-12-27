"""100-style composable cinema & visual grammar matrix (10 categories x 10 styles).

  reelforge styles-matrix [--category CAT] [--tier TIER] [--compose EXPR] [--json]

Clean-Room synthesis extending ReelForge's 22 canonical StylePacks into 100 orthogonal,
honesty-tiered visual styles covering cinema narrative, commercial product, papercraft,
3D Gaussian Splatting (3DGS), product UI Shotcraft, editorial motion 2D, anime/illustration,
data/math (Manim), film/tape retro, and social hook creator formats. Every style maps cleanly
to both a canonical `StylePack` (`base_pack_id`) and a `STYLE_BENCHMARKS` track (`benchmark_style_id`).
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, replace
from typing import Any, Literal

HonestyTier = Literal["native_cpu", "asset_driven_cpu", "animatic_preview", "cloud_recommended"]
EngineKind = Literal["canvas2d", "threejs", "html_video", "manim", "blender_stage", "cloud_i2v"]
MotionArchetype = Literal["snappy", "smooth", "bouncy", "editorial", "mechanical"]


@dataclass(frozen=True)
class ComposableStyleSpec:
    """One immutable entry in the 100-style orthogonal visual grammar matrix."""

    id: str
    category: str
    title: str
    title_zh: str
    honesty_tier: HonestyTier
    base_pack_id: str
    benchmark_style_id: str
    engine: EngineKind
    palette_tokens: dict[str, str]
    typography_profile: dict[str, Any]
    motion_archetype: MotionArchetype
    camera_grammar: dict[str, Any]
    anti_slop_profile: str
    surface_material: str = "clean_matte"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# (id, title, title_zh, honesty_tier, base_pack_id, benchmark_style_id, engine, motion_archetype, surface_material, primary, accent, bg)
_RAW_MATRIX: dict[str, list[tuple[str, str, str, HonestyTier, str, str, EngineKind, MotionArchetype, str, str, str, str]]] = {
    "01_cinema_narrative": [
        ("anamorphic_blockbuster", "Anamorphic Blockbuster", "變形寬銀幕商業大片", "cloud_recommended", "blockbuster", "luxury_editorial",
         "cloud_i2v", "editorial", "anamorphic_halation", "#FAF6EE", "#D69E4E", "#0E141C"),
        ("neo_noir_rain", "Neo-Noir Rain", "新黑色雨夜電影", "asset_driven_cpu", "noir_mystery", "silent_hook_twist",
         "canvas2d", "editorial", "wet_asphalt_specular", "#F4EFE6", "#4CA6C8", "#0A0C10"),
        ("a24_handheld_16mm", "A24 Handheld 16mm", "獨立電影 16mm 手持", "cloud_recommended", "blockbuster", "luxury_editorial",
         "cloud_i2v", "smooth", "organic_16mm_grain", "#F7F3EA", "#B86B43", "#1A1815"),
        ("step_print_cinema", "Step-Print Cinema", "抽幀慢門迷離電影", "asset_driven_cpu", "noir_mystery", "luxury_editorial",
         "canvas2d", "editorial", "warm_tungsten_smear", "#FFF5E2", "#D95D39", "#17110E"),
        ("wes_symmetrical_pastel", "Symmetrical Pastel Cinema", "置中對稱柔彩敘事", "asset_driven_cpu", "fresh_pastel", "silent_hook_twist",
         "canvas2d", "mechanical", "matte_pastel_set", "#221E1A", "#E38B73", "#F4E8D8"),
        ("nordic_cold_minimal", "Nordic Cold Minimal", "北歐冷調極簡電影", "cloud_recommended", "blockbuster", "luxury_editorial",
         "cloud_i2v", "editorial", "diffused_overcast", "#EFF3F6", "#6D8BA0", "#161C22"),
        ("golden_hour_docu", "Golden Hour Docu", "黃金時刻紀實光影", "asset_driven_cpu", "vox_documentary", "luxury_editorial",
         "canvas2d", "smooth", "sunlit_lens_flare", "#FAF6EC", "#E2A64B", "#1C1610"),
        ("night_market_neon", "Night Market Cinema", "夜市煙火霓虹紀實", "cloud_recommended", "noir_mystery", "hyper_asmr_bev_food",
         "cloud_i2v", "snappy", "practical_sign_bokeh", "#FFF8EC", "#E87A3E", "#121016"),
        ("handheld_verite", "Handheld Verite", "手持真實電影感", "cloud_recommended", "blockbuster", "silent_hook_twist",
         "cloud_i2v", "smooth", "natural_window_light", "#F5F2EB", "#C98D55", "#1C1A17"),
        ("silent_luxury_editorial", "Silent Luxury Editorial", "無聲靜奢精品大片", "cloud_recommended", "commercial_ad", "luxury_editorial",
         "cloud_i2v", "editorial", "sculpted_daylight", "#FAF6EE", "#D6B46C", "#121110"),
    ],
    "02_commercial_product": [
        ("dark_studio_specular", "Dark Studio Specular", "深奢棚拍高光產品", "cloud_recommended", "product_cinema_3d", "product_cinema_fooh",
         "blender_stage", "editorial", "obsidian_pbr_rim", "#FAF6EE", "#D89A4B", "#0C0D10"),
        ("sunlit_tabletop_macro", "Sunlit Tabletop Macro", "午後陽光木桌微距", "cloud_recommended", "commercial_ad", "hyper_asmr_bev_food",
         "cloud_i2v", "smooth", "warm_timber_caustic", "#FAF6EC", "#C97D3A", "#1E1610"),
        ("fooh_giant_monument", "FOOH Giant Monument", "超現實街頭巨物 FOOH", "cloud_recommended", "product_cinema_3d", "product_cinema_fooh",
         "blender_stage", "smooth", "daylight_shadow_catcher", "#F8F6F0", "#E05A2B", "#1B2028"),
        ("liquid_slowmo_caustics", "Liquid Slow-Mo Caustics", "慢動作流體冰塊焦散", "cloud_recommended", "product_cinema_3d", "hyper_asmr_bev_food",
         "blender_stage", "editorial", "refractive_crystal_glass", "#FFFBF2", "#E69F45", "#100D0B"),
        ("cosmetic_frosted_glass", "Cosmetic Frosted Glass", "精品霧面玻璃美妝", "cloud_recommended", "commercial_ad", "luxury_editorial",
         "blender_stage", "editorial", "frosted_sss_glass", "#FDFBF7", "#D9B6A3", "#1C1917"),
        ("watchmaker_precision", "Watchmaker Precision", "精密時計微距金屬", "cloud_recommended", "product_cinema_3d", "product_cinema_fooh",
         "blender_stage", "mechanical", "brushed_titanium_pbr", "#F5F7FA", "#C8A96B", "#0A0B0E"),
        ("minimalist_lookbook", "Minimalist Lookbook", "極簡雜誌畫報型錄", "asset_driven_cpu", "commercial_ad", "luxury_editorial",
         "canvas2d", "editorial", "matte_plaster_studio", "#1C1916", "#C8A26A", "#F4EFE7"),
        ("unboxing_tactile_pov", "Unboxing Tactile POV", "高質感第一人稱開箱", "asset_driven_cpu", "commercial_ad", "hyper_asmr_bev_food",
         "canvas2d", "snappy", "crisp_paperboard_pov", "#FAF6EE", "#D97B38", "#181412"),
        ("food_steam_tabletop", "Food Steam Tabletop", "熱氣騰騰料理桌拍", "cloud_recommended", "commercial_ad", "hyper_asmr_bev_food",
         "cloud_i2v", "smooth", "backlit_steam_gloss", "#FFF7E8", "#E06D32", "#17110C"),
        ("architectural_space_tour", "Architectural Space Tour", "建築空間光影巡禮", "cloud_recommended", "spatial_scan_3d", "luxury_editorial",
         "blender_stage", "editorial", "raw_concrete_sunbeam", "#F4F2ED", "#B99A6B", "#181A1C"),
    ],
    "03_papercraft_tactile": [
        ("papercraft_popup", "Laser-Cut Pop-Up Book", "雷射切割立體紙藝書", "native_cpu", "storybook_25d", "product_cinema_fooh",
         "threejs", "bouncy", "laser_cut_cardstock", "#FFF9F0", "#D96B43", "#1F1A17"),
        ("origami_unfold_diorama", "Origami Unfold Diorama", "摺紙鉸鏈展開微縮舞台", "native_cpu", "storybook_25d", "product_cinema_fooh",
         "threejs", "smooth", "folded_cotton_paper", "#FAF6EC", "#3C7A89", "#181B20"),
        ("stop_motion_clay", "Stop-Motion Clay", "黏土逐格定格動畫", "asset_driven_cpu", "claymation_stopmo", "silent_hook_twist",
         "canvas2d", "bouncy", "fingerprinted_polymer_clay", "#FFF8EE", "#E07A5F", "#262322"),
        ("cutout_zine_collage", "Cutout Zine Collage", "手工剪報拼貼誌", "native_cpu", "kinetic_editorial", "kinetic_explainer",
         "canvas2d", "snappy", "torn_newsprint_edge", "#F7F3E8", "#D6453A", "#1C1A18"),
        ("riso_duotone_print", "Riso Duotone Print", "孔版雙色錯位印刷", "native_cpu", "kinetic_editorial", "kinetic_explainer",
         "canvas2d", "snappy", "soy_ink_halftone", "#FAF4E6", "#E04E39", "#1A2B4C"),
        ("letterpress_emboss", "Letterpress Emboss", "活版凸印棉紙質感", "native_cpu", "commercial_ad", "luxury_editorial",
         "canvas2d", "editorial", "debossed_cotton_rag", "#24201C", "#B88C4A", "#F2ECE1"),
        ("woodblock_ukiyoe", "Woodblock Ukiyo-e", "木刻浮世繪套印", "asset_driven_cpu", "storybook_25d", "anime_cinematic_cm",
         "canvas2d", "editorial", "washi_woodgrain_ink", "#F6EEDF", "#C44536", "#1C2D42"),
        ("felt_miniature_stage", "Felt Miniature Stage", "羊毛氈微縮劇場", "cloud_recommended", "claymation_stopmo", "hd2d_pixel_diorama",
         "blender_stage", "bouncy", "fuzzy_wool_felt", "#FFF8F0", "#E39B4F", "#211B18"),
        ("blueprint_vellum_fold", "Blueprint Vellum Fold", "描圖紙建築藍圖摺疊", "native_cpu", "spatial_scan_3d", "kinetic_explainer",
         "threejs", "mechanical", "translucent_vellum_grid", "#EDF4FA", "#5BB0E5", "#0E243B"),
        ("cardboard_shadow_theater", "Cardboard Shadow Theater", "瓦楞紙剪影光影劇場", "native_cpu", "storybook_25d", "silent_hook_twist",
         "threejs", "editorial", "kraft_board_backlight", "#FFF2D6", "#E59845", "#14110E"),
    ],
    "04_spatial_3dgs_cgi": [
        ("spatial_3dgs_flythrough", "3DGS Architectural Flythrough", "3D 高斯潑濺空間飛越", "asset_driven_cpu", "spatial_scan_3d", "product_cinema_fooh",
         "threejs", "smooth", "gaussian_splat_lod", "#F5F7FA", "#4DA6FF", "#0E131A"),
        ("spatial_3dgs_turntable", "3DGS Product Turntable", "3DGS 實景掃描轉盤", "asset_driven_cpu", "product_cinema_3d", "product_cinema_fooh",
         "threejs", "editorial", "gaussian_splat_studio", "#FAF6EE", "#D69E4E", "#101216"),
        ("isometric_toy_diorama", "Isometric Miniature Diorama", "等距微縮建築立體模型", "cloud_recommended", "cgi_3d", "hd2d_pixel_diorama",
         "blender_stage", "smooth", "tilt_shift_pbr_miniature", "#FAF7F0", "#E38B4F", "#1B222C"),
        ("hd2d_tilt_shift_pixel", "HD-2D Tilt-Shift Pixel", "HD-2D 移軸體積光像素", "cloud_recommended", "hi_bit_pixel", "hd2d_pixel_diorama",
         "blender_stage", "editorial", "volumetric_bayer_pixel", "#FFF4DF", "#E89B3C", "#131724"),
        ("glassmorphism_pbr", "Optical Glass PBR", "物理折射光學玻璃 3D", "native_cpu", "cgi_3d", "product_cinema_fooh",
         "threejs", "smooth", "dispersive_crystal_pbr", "#F8FBFF", "#58B4D1", "#0C1118"),
        ("brutalist_concrete_3d", "Brutalist Concrete 3D", "粗獷清水模建築 3D", "cloud_recommended", "spatial_scan_3d", "luxury_editorial",
         "blender_stage", "mechanical", "poured_concrete_shadow", "#F2F0EC", "#D96A3B", "#1A1B1D"),
        ("wireframe_cad_explode", "Wireframe CAD Explode", "精密線框掃描拆解", "native_cpu", "spatial_scan_3d", "product_cinema_fooh",
         "threejs", "mechanical", "holographic_cad_mesh", "#EBF8FF", "#2DC7E8", "#080D14"),
        ("volumetric_godray_shrine", "Volumetric God-Ray Stage", "體積丁達爾光柱殿堂", "cloud_recommended", "cgi_3d", "anime_cinematic_cm",
         "blender_stage", "editorial", "volumetric_scatter_shaft", "#FFF6E5", "#F0AE4A", "#111622"),
        ("procedural_botanical_3d", "Procedural Botanical 3D", "程序化植物微距 3D", "cloud_recommended", "cgi_3d", "hyper_asmr_bev_food",
         "blender_stage", "smooth", "subsurface_leaf_dew", "#F7FBF4", "#63A355", "#101B14"),
        ("floating_museum_gallery", "Floating Museum Gallery", "漂浮當代藝廊展廳", "native_cpu", "spatial_scan_3d", "luxury_editorial",
         "threejs", "editorial", "gallery_spotlight_plaster", "#F7F5F0", "#C59D5F", "#17181B"),
    ],
    "05_product_ui_shotcraft": [
        ("linear_dark_kinetic_ui", "Linear Dark Kinetic UI", "極簡深色動效介面展示", "native_cpu", "saas_demo", "kinetic_explainer",
         "html_video", "snappy", "precision_dark_surface", "#F7F8FA", "#5E9EFF", "#0C0E12"),
        ("stripe_bento_reveal", "Editorial Bento Reveal", "模組化便當格產品揭示", "native_cpu", "saas_demo", "kinetic_explainer",
         "html_video", "smooth", "crisp_card_elevation", "#141821", "#2F7BF6", "#F7F9FC"),
        ("apple_spec_keynote", "Keynote Spec Stage", "旗艦發表會規格舞台", "native_cpu", "saas_demo", "luxury_editorial",
         "html_video", "editorial", "deep_stage_spotlight", "#FAFAFC", "#D4B46A", "#090A0D"),
        ("raycast_command_spotlight", "Command Palette Spotlight", "指令列焦點聚光操作", "native_cpu", "saas_demo", "kinetic_explainer",
         "html_video", "snappy", "crisp_command_glass", "#F4F6F8", "#FF6363", "#111318"),
        ("notion_clean_workspace", "Clean Document Workspace", "清爽紙面工作區演示", "native_cpu", "saas_demo", "kinetic_explainer",
         "html_video", "smooth", "editorial_paper_ui", "#1D1B18", "#D97736", "#FAF9F5"),
        ("terminal_code_flow", "Terminal Code Flow", "終端機程式碼即時流", "native_cpu", "saas_demo", "kinetic_explainer",
         "html_video", "mechanical", "monospace_crisp_shell", "#E9F1F7", "#48C78E", "#0D1117"),
        ("saas_metrics_orbit", "Metrics Growth Orbit", "核心指標立體環繞聚焦", "native_cpu", "saas_demo", "kinetic_explainer",
         "html_video", "snappy", "high_contrast_kpi_tile", "#F6F8FA", "#2EB67D", "#0E131B"),
        ("mobile_gesture_walk", "Mobile Gesture Walkthrough", "手機手勢微互動導覽", "native_cpu", "saas_demo", "kinetic_explainer",
         "html_video", "bouncy", "bezel_specular_device", "#F5F7FA", "#3B82F6", "#10141C"),
        ("changelog_split_diff", "Changelog Split Diff", "前後版本對比拆解", "native_cpu", "saas_demo", "kinetic_explainer",
         "html_video", "snappy", "dual_pane_diff_grid", "#F4F6F9", "#34D399", "#0F141A"),
        ("interactive_pricing_stage", "Interactive Feature Stage", "分層特性比較焦點台", "native_cpu", "saas_demo", "kinetic_explainer",
         "html_video", "smooth", "layered_sheet_shadow", "#181B20", "#E07A2F", "#F4F5F7"),
    ],
    "06_editorial_motion_2d": [
        ("vox_map_explainer", "Editorial Map Explainer", "新聞雜誌地圖解說", "native_cpu", "vox_documentary", "kinetic_explainer",
         "canvas2d", "editorial", "textured_editorial_paper", "#1A1917", "#F2C12E", "#F4EFE2"),
        ("kurzgesagt_flat_vector", "Layered Flat Vector", "高工藝扁平向量科普", "native_cpu", "motion_2d", "kinetic_explainer",
         "canvas2d", "bouncy", "luminous_vector_shapes", "#FFFDF7", "#F4A261", "#14213D"),
        ("swiss_international_grid", "Swiss International Grid", "瑞士國際主義網格排版", "native_cpu", "kinetic_editorial", "kinetic_explainer",
         "canvas2d", "mechanical", "stark_grid_print", "#141414", "#E6392E", "#F5F4F0"),
        ("kinetic_serif_manifesto", "Kinetic Serif Manifesto", "動態襯線字體宣言", "native_cpu", "kinetic_editorial", "luxury_editorial",
         "canvas2d", "editorial", "editorial_dark_vignette", "#FAF6EE", "#D6B46C", "#121110"),
        ("bauhaus_primary_geo", "Bauhaus Primary Geometry", "包浩斯原色幾何動態", "native_cpu", "motion_2d", "kinetic_explainer",
         "canvas2d", "mechanical", "matte_poster_stock", "#161616", "#D93829", "#F2EAD8"),
        ("newspaper_headline_cut", "Newspaper Headline Cut", "報紙頭條剪影快切", "native_cpu", "vox_documentary", "kinetic_explainer",
         "canvas2d", "snappy", "archival_newsprint", "#181715", "#C84B31", "#ECE6D8"),
        ("infographic_bar_race", "Infographic Data Race", "資訊圖表動態排行", "native_cpu", "motion_2d", "kinetic_explainer",
         "canvas2d", "snappy", "clean_chart_canvas", "#F7F8FA", "#38BDF8", "#101622"),
        ("whiteboard_chalk_sketch", "Whiteboard Sketch Flow", "白板手繪筆觸推演", "native_cpu", "stick_whiteboard", "kinetic_explainer",
         "canvas2d", "bouncy", "matte_board_marker", "#1F2328", "#E05A47", "#F9F8F4"),
        ("editorial_magazine_flip", "Editorial Magazine Flip", "精品雜誌翻頁編排", "native_cpu", "kinetic_editorial", "luxury_editorial",
         "canvas2d", "editorial", "coated_magazine_gloss", "#1A1816", "#B88D52", "#F6F2EA"),
        ("minimal_lower_thirds_doc", "Minimal Documentary Deck", "極簡紀錄片字卡系統", "native_cpu", "vox_documentary", "kinetic_explainer",
         "canvas2d", "editorial", "clean_film_band", "#FAF8F2", "#D9A441", "#141619"),
    ],
    "07_anime_illustration": [
        ("shinkai_sky_cel", "Shinkai Sky Cel CM", "新海誠逆光蒼穹動漫 CM", "cloud_recommended", "anime_cel", "anime_cinematic_cm",
         "blender_stage", "editorial", "cel_tyndall_bloom", "#FFFBF0", "#F4A442", "#1B3B6F"),
        ("ova_90s_grain_cel", "90s OVA Grain Cel", "90 年代賽璐珞顆粒動畫", "asset_driven_cpu", "anime_cel", "anime_cinematic_cm",
         "canvas2d", "editorial", "analog_cel_halation", "#FAF2E0", "#D95D48", "#1A1E2B"),
        ("manga_speedline_panel", "Manga Speedline Panel", "漫畫分格速度線動態漫", "native_cpu", "anime_cel", "anime_cinematic_cm",
         "canvas2d", "snappy", "screen_tone_ink", "#141414", "#E63946", "#FAF9F5"),
        ("watercolor_wash_ink", "Watercolor Wash Ink", "水彩暈染手繪插畫", "asset_driven_cpu", "fresh_pastel", "anime_cinematic_cm",
         "canvas2d", "smooth", "cold_press_watercolor", "#2A2520", "#D97A54", "#F7F1E5"),
        ("gouache_storybook", "Gouache Storybook 2.5D", "不透明水彩繪本 2.5D", "asset_driven_cpu", "storybook_25d", "anime_cinematic_cm",
         "canvas2d", "smooth", "matte_gouache_brush", "#FFF9F0", "#E08E45", "#24303C"),
        ("sumie_brush_scroll", "Sumi-e Brush Scroll", "水墨飛白長卷意境", "asset_driven_cpu", "storybook_25d", "luxury_editorial",
         "canvas2d", "editorial", "xuan_paper_ink_wash", "#1B1A18", "#B3392A", "#F2ECE0"),
        ("lofi_study_loop", "Lo-Fi Warm Window Loop", "暖燈窗邊靜謐循環動畫", "asset_driven_cpu", "anime_cel", "anime_cinematic_cm",
         "canvas2d", "smooth", "warm_desk_lamp_cel", "#FFF2DC", "#E89B54", "#1F2032"),
        ("chibi_character_skit", "2.5D Character Skit", "2.5D 立繪角色短劇", "native_cpu", "live2d_vtuber", "silent_hook_twist",
         "canvas2d", "bouncy", "clean_vector_puppet", "#FFFDF7", "#F28482", "#1E2433"),
        ("comic_halftone_pop", "Comic Halftone Pop", "美漫網點高反差普普", "native_cpu", "anime_cel", "silent_hook_twist",
         "canvas2d", "snappy", "ben_day_dot_print", "#FFFDF5", "#F4B400", "#182238"),
        ("cyberpunk_cel_shade", "High-Contrast Cel Action", "高張力動作賽璐珞商業片", "cloud_recommended", "donghua_3d", "anime_cinematic_cm",
         "blender_stage", "snappy", "sharp_rim_cel_ink", "#F7FAFC", "#F25C54", "#101522"),
    ],
    "08_data_science_math": [
        ("manim_dark_math", "Manim Dark Math", "Manim 深色數學公式推導", "native_cpu", "motion_2d", "kinetic_explainer",
         "manim", "smooth", "crisp_latex_vector", "#F8FAFC", "#58C4DD", "#0F141B"),
        ("satellite_tactical_brief", "Satellite Tactical Briefing", "衛星視角地緣座標簡報", "native_cpu", "vox_documentary", "kinetic_explainer",
         "canvas2d", "mechanical", "topo_radar_grid", "#EDF6F9", "#E6A93C", "#0D171F"),
        ("microscopic_bio_cell", "Microscopic Bio Visual", "微觀科學結構視覺化", "cloud_recommended", "cgi_3d", "kinetic_explainer",
         "blender_stage", "smooth", "translucent_macro_depth", "#F5FBF8", "#4BB3A7", "#0D1A1E"),
        ("circuit_pcb_trace", "Circuit PCB Trace", "電路板脈衝光路拆解", "native_cpu", "spatial_scan_3d", "kinetic_explainer",
         "threejs", "mechanical", "copper_solder_mask", "#F0F8F5", "#D4A33E", "#0B1D17"),
        ("financial_candlestick_pulse", "Financial Market Pulse", "金融數據走勢動態簡報", "native_cpu", "motion_2d", "kinetic_explainer",
         "manim", "snappy", "precision_chart_dark", "#F5F7FA", "#22C55E", "#0C1118"),
        ("network_graph_cascade", "Network Graph Cascade", "節點拓撲網絡擴散", "native_cpu", "motion_2d", "kinetic_explainer",
         "manim", "smooth", "luminous_node_graph", "#F2F6FA", "#38BDF8", "#0E131D"),
        ("topographic_contour_map", "Topographic Contour Map", "等高線地形立體展開", "native_cpu", "spatial_scan_3d", "kinetic_explainer",
         "threejs", "editorial", "engraved_contour_lines", "#F4EFE6", "#D98A3C", "#161B19"),
        ("acoustic_waveform_lab", "Acoustic Waveform Lab", "聲學頻譜與物理波形實驗", "native_cpu", "kinetic_lyric", "hyper_asmr_bev_food",
         "canvas2d", "snappy", "oscilloscope_trace", "#F8FAFC", "#E89B3C", "#0E1116"),
        ("timeline_era_scroll", "Historical Era Timeline", "歷史時間軸長鏡頭橫移", "native_cpu", "vox_documentary", "kinetic_explainer",
         "canvas2d", "editorial", "archival_vellum_scroll", "#1F1C18", "#B85D3B", "#F3EDE0"),
        ("physics_pendulum_sim", "Physics Mechanism Sim", "物理力學模擬演示", "native_cpu", "motion_2d", "kinetic_explainer",
         "manim", "mechanical", "blueprint_vector_sim", "#F5F7FA", "#F59E0B", "#111622"),
    ],
    "09_film_tape_retro": [
        ("super8_home_reel", "Super 8 Home Reel", "超八釐米復古家用膠片", "asset_driven_cpu", "blockbuster", "luxury_editorial",
         "canvas2d", "smooth", "warm_super8_gate_weave", "#FAF3E4", "#D97A3E", "#1A140F"),
        ("vhs_1994_tracking", "VHS 1994 Analog Tape", "1994 類比錄影帶掃描線", "native_cpu", "noir_mystery", "silent_hook_twist",
         "canvas2d", "mechanical", "chroma_bleed_scanline", "#F2F4F8", "#E05A47", "#14161E"),
        ("polaroid_instant_stack", "Polaroid Instant Stack", "拍立得相紙逐張堆疊", "asset_driven_cpu", "fresh_pastel", "luxury_editorial",
         "canvas2d", "bouncy", "matte_instant_border", "#24201B", "#D9824B", "#F2ECE2"),
        ("crt_phosphor_terminal", "CRT Phosphor Terminal", "復古陰極射線管終端", "native_cpu", "hi_bit_pixel", "kinetic_explainer",
         "canvas2d", "mechanical", "amber_phosphor_glow", "#FFE3A3", "#F59E0B", "#120F0A"),
        ("kodachrome_16mm_travel", "16mm Kodachrome Travel", "16mm 經典正片旅行紀實", "asset_driven_cpu", "blockbuster", "luxury_editorial",
         "canvas2d", "editorial", "rich_slide_film_grain", "#FAF5E8", "#D15238", "#181410"),
        ("photocopy_punk_flyer", "Photocopy Zine Flyer", "影印高反差獨立傳單", "native_cpu", "kinetic_editorial", "silent_hook_twist",
         "canvas2d", "snappy", "high_contrast_toner", "#F4F2EC", "#D93829", "#141414"),
        ("microfilm_archive", "Microfilm Archive Reader", "微縮膠片歷史檔案查閱", "native_cpu", "vox_documentary", "kinetic_explainer",
         "canvas2d", "mechanical", "silver_halide_monochrome", "#EFECE6", "#C89D54", "#17181A"),
        ("silent_era_intertitle", "Silent Era Intertitle", "默片時代古典襯線字卡", "native_cpu", "noir_mystery", "silent_hook_twist",
         "canvas2d", "editorial", "silver_nitrate_vignette", "#F6F1E5", "#C7A86B", "#11100E"),
        ("broadcast_news_1988", "Broadcast News 1988", "1988 經典新聞棚播框", "native_cpu", "vox_documentary", "kinetic_explainer",
         "canvas2d", "snappy", "analog_broadcast_chyron", "#F8FAFC", "#DC2626", "#132238"),
        ("pixel_16bit_rpg", "16-Bit RPG Cutscene", "16 位元精靈像素過場", "native_cpu", "hi_bit_pixel", "hd2d_pixel_diorama",
         "threejs", "bouncy", "ordered_bayer_16bit", "#FFF8E7", "#E69F38", "#161B2E"),
    ],
    "10_social_hook_creator": [
        ("split_screen_reaction", "Split-Screen Contrast", "上下分屏高對比反應", "native_cpu", "faceless_split", "silent_hook_twist",
         "canvas2d", "snappy", "dual_stream_clean_divider", "#FAF8F4", "#E66C37", "#14161A"),
        ("podcast_waveform_clip", "Podcast Editorial Clip", "播客精華雙語聲波切片", "native_cpu", "podcast_split", "kinetic_explainer",
         "canvas2d", "snappy", "studio_mic_warm_grade", "#FAF6EE", "#E6A23C", "#14171F"),
        ("before_after_wipe_lab", "Before-After Wipe Lab", "前後狀態滑動對比實驗", "asset_driven_cpu", "commercial_ad", "hyper_asmr_bev_food",
         "canvas2d", "snappy", "clean_split_wipe", "#FAF6EE", "#2EB67D", "#15181C"),
        ("asmr_desk_pov", "ASMR Desk POV Ritual", "桌面第一人稱療癒儀式", "cloud_recommended", "commercial_ad", "hyper_asmr_bev_food",
         "cloud_i2v", "smooth", "natural_daylight_wood", "#FAF6EC", "#C98542", "#1B1612"),
        ("greenscreen_newsroom", "Creator Commentary Desk", "創作者實況評析桌面", "asset_driven_cpu", "podcast_split", "kinetic_explainer",
         "canvas2d", "snappy", "clean_cutout_editorial", "#F8FAFC", "#3B82F6", "#111827"),
        ("first_person_vlog", "Authentic Handheld Vlog", "真實原生第一人稱日常", "cloud_recommended", "commercial_ad", "hyper_asmr_bev_food",
         "cloud_i2v", "smooth", "native_daylight_handheld", "#FAF7F2", "#D97736", "#1A1714"),
        ("two_person_pantry_skit", "Workplace Twist Micro-Skit", "職場茶水間反轉微短劇", "cloud_recommended", "blockbuster", "silent_hook_twist",
         "cloud_i2v", "snappy", "natural_office_daylight", "#FAF6EE", "#E07A38", "#1A1918"),
        ("rapid_3beat_myth_bust", "Rapid 3-Beat Myth Bust", "三拍反常識迷思拆解", "native_cpu", "kinetic_editorial", "kinetic_explainer",
         "canvas2d", "snappy", "bold_editorial_contrast", "#FFFDF7", "#EF4444", "#12151C"),
        ("silent_loop_riddle", "Silent Loop Visual Riddle", "無聲首尾循環視覺謎題", "asset_driven_cpu", "kinetic_editorial", "silent_hook_twist",
         "canvas2d", "editorial", "seamless_loop_dark_stage", "#FAF6EE", "#D6B46C", "#101216"),
        ("countdown_top5_list", "Editorial Countdown List", "節奏倒數精選清單", "native_cpu", "motion_2d", "kinetic_explainer",
         "canvas2d", "snappy", "numbered_editorial_card", "#FAF8F5", "#F59E0B", "#141821"),
    ],
}


def _build_matrix() -> dict[str, ComposableStyleSpec]:
    out: dict[str, ComposableStyleSpec] = {}
    for cat, items in _RAW_MATRIX.items():
        for sid, title, title_zh, tier, base_pack, bench_id, engine, archetype, material, fg, accent, bg in items:
            out[sid] = ComposableStyleSpec(
                id=sid,
                category=cat,
                title=title,
                title_zh=title_zh,
                honesty_tier=tier,
                base_pack_id=base_pack,
                benchmark_style_id=bench_id,
                engine=engine,
                palette_tokens={"fg": fg, "accent": accent, "bg": bg},
                typography_profile={
                    "preset": "editorial_clean" if archetype == "editorial" else "bold_pop",
                    "weight": 620 if archetype == "editorial" else 700,
                    "strip_trailing_punct": archetype == "editorial",
                },
                motion_archetype=archetype,
                camera_grammar={
                    "lens_mm": 65 if archetype == "editorial" else 35,
                    "movement": "slow_push" if archetype in ("editorial", "smooth") else "snap_cut",
                    "continuous_camera": engine in ("html_video", "threejs", "blender_stage"),
                },
                anti_slop_profile="symmetrical_allowed" if sid == "wes_symmetrical_pastel" else "strict_editorial",
                surface_material=material,
            )
    return out


STYLE_MATRIX_100: dict[str, ComposableStyleSpec] = _build_matrix()
STYLE_MATRIX_CATEGORIES: tuple[str, ...] = tuple(_RAW_MATRIX.keys())

# Orthogonal modifiers usable with '+' composition expressions (e.g. "papercraft_popup+editorial_warm")
ORTHOGONAL_MODIFIERS: dict[str, dict[str, Any]] = {
    "editorial_warm": {
        "palette_tokens": {"fg": "#FAF6EE", "accent": "#D6B46C", "bg": "#15120F"},
        "motion_archetype": "editorial",
        "surface_material": "warm_film_editorial",
    },
    "high_contrast_noir": {
        "palette_tokens": {"fg": "#F7F5F0", "accent": "#E05A2B", "bg": "#090A0D"},
        "motion_archetype": "editorial",
        "surface_material": "sculpted_noir_rim",
    },
    "snappy_social": {
        "motion_archetype": "snappy",
        "camera_grammar": {"lens_mm": 35, "movement": "whip_match", "continuous_camera": True},
    },
    "macro_glass": {
        "camera_grammar": {"lens_mm": 100, "movement": "orbital_macro", "continuous_camera": True},
        "surface_material": "refractive_crystal_glass",
    },
    "silent_luxury": {
        "motion_archetype": "editorial",
        "typography_profile": {"preset": "editorial_clean", "weight": 620, "strip_trailing_punct": True, "text_free_target": 0.60},
    },
}


def list_style_matrix(
    *,
    category: str | None = None,
    honesty_tier: str | None = None,
) -> list[ComposableStyleSpec]:
    """Return filtered specs from the 100-style composable visual matrix."""
    specs = list(STYLE_MATRIX_100.values())
    if category:
        cat_norm = category.strip().lower()
        specs = [s for s in specs if s.category == cat_norm or s.category.endswith(f"_{cat_norm}")]
    if honesty_tier:
        tier_norm = honesty_tier.strip().lower()
        specs = [s for s in specs if s.honesty_tier == tier_norm]
    return specs


def compose_styles(base_id: str, *, overrides: dict[str, Any] | None = None) -> ComposableStyleSpec:
    """Return a new immutable ComposableStyleSpec derived from base_id without mutating the registry."""
    key = base_id.strip().lower().replace("-", "_")
    if key not in STYLE_MATRIX_100:
        raise ValueError(f"unknown style matrix id {base_id!r}; expected one of 100 registered styles")
    spec = STYLE_MATRIX_100[key]
    if not overrides:
        return spec
    updates: dict[str, Any] = {}
    for k, v in overrides.items():
        if k in ("palette_tokens", "typography_profile", "camera_grammar") and isinstance(v, dict):
            merged = dict(getattr(spec, k))
            merged.update(v)
            updates[k] = merged
        elif hasattr(spec, k):
            updates[k] = v
    return replace(spec, **updates)


def resolve_style_matrix(expr: str) -> ComposableStyleSpec:
    """Resolve either a single style matrix id or a '+' composed expression (e.g. 'papercraft_popup+editorial_warm')."""
    parts = [p.strip().lower().replace("-", "_") for p in expr.split("+") if p.strip()]
    if not parts:
        raise ValueError("empty style expression")
    spec = compose_styles(parts[0])
    if len(parts) == 1:
        return spec
    composed_id = parts[0]
    for mod in parts[1:]:
        if mod in ORTHOGONAL_MODIFIERS:
            spec = compose_styles(spec.id, overrides=ORTHOGONAL_MODIFIERS[mod]) if composed_id == spec.id else replace(
                spec,
                **{
                    k: ({**getattr(spec, k), **v} if isinstance(v, dict) else v)
                    for k, v in ORTHOGONAL_MODIFIERS[mod].items()
                },
            )
            composed_id = f"{composed_id}+{mod}"
        elif mod in STYLE_MATRIX_100:
            other = STYLE_MATRIX_100[mod]
            spec = replace(
                spec,
                palette_tokens=dict(other.palette_tokens),
                motion_archetype=other.motion_archetype,
                surface_material=f"{spec.surface_material}+{other.surface_material}",
            )
            composed_id = f"{composed_id}+{mod}"
        else:
            valid_mods = ", ".join(sorted(ORTHOGONAL_MODIFIERS))
            raise ValueError(f"unknown composition modifier {mod!r}; use another matrix id or modifier ({valid_mods})")
    return replace(spec, id=composed_id)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="reelforge styles-matrix",
        description="Inspect or compose across ReelForge's 100-style visual grammar matrix (10 categories x 10 styles).",
    )
    ap.add_argument("--category", default="", help="filter by category id (e.g. 03_papercraft_tactile or papercraft_tactile)")
    ap.add_argument("--tier", default="", help="filter by honesty tier (native_cpu|asset_driven_cpu|animatic_preview|cloud_recommended)")
    ap.add_argument("--compose", default="", help="resolve a single id or '+' composition expression (e.g. papercraft_popup+editorial_warm)")
    ap.add_argument("--json", action="store_true", dest="as_json", help="emit JSON output")
    args = ap.parse_args(argv)
    try:
        if args.compose:
            spec = resolve_style_matrix(args.compose)
            print(json.dumps(spec.to_dict(), ensure_ascii=False, indent=2))
            return 0
        specs = list_style_matrix(category=args.category or None, honesty_tier=args.tier or None)
        payload = {
            "total_styles": len(specs),
            "categories": list(STYLE_MATRIX_CATEGORIES),
            "modifiers": sorted(ORTHOGONAL_MODIFIERS),
            "styles": [s.to_dict() for s in specs],
        }
        if args.as_json:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            print(f"ReelForge Style Matrix: {len(specs)} styles ({len(STYLE_MATRIX_CATEGORIES)} categories)")
            for s in specs:
                print(f"  {s.id:<28} [{s.category}] tier={s.honesty_tier:<17} engine={s.engine:<13} bench={s.benchmark_style_id}")
        return 0
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
