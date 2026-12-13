# Real-photo document outline set: sources and licences

Pictures of cards, receipts and sheets in photos, and of scenes with no document, used only to evaluate document outline finders (`outline_score.py`). The pictures and the corner truth are not in this repository; they are fetched from the sources below and marked by hand (eval truth). Two sources:

**MIDV-2020 photos (66+10 pictures).** Photographs of printed mock identity documents on ordinary backgrounds, with the dataset own document quadrilaterals as truth (Bulatov et al., "MIDV-2020: A Comprehensive Benchmark Dataset for Identity Document Analysis", Computer Optics 46(2), 2022, doi:10.18287/2412-6179-CO-1006). Source: Zenodo record 18786808 (`photo.tar`). The dataset licence file states: "This work is licensed under the Creative Commons Attribution-ShareAlike 2.5 Generic License." Verdict: OK with conditions (attribution to the dataset authors, citation of the paper; the pictures are used for evaluation and not redistributed; the generated faces come from Generated Photos and the licence file asks for that attribution in derivative works). Only the document types `alb_id`, `fin_id` and `grc_passport` are used, and every picture of those three types is held out of training.

**Wikimedia Commons (128 pictures, 58 with a document and 70 without).** Each file keeps its own licence from its Commons page; only CC0, public domain, CC BY and CC BY-SA files were kept (clauses as in `rectify-commons-licences.md`).

| id | licence | author | page |
|---|---|---|---|
| commons_k060 | CC0 | Sakurakat | https://commons.wikimedia.org/wiki/File:Bill_Vishwanand_2026-01-28.jpg |
| commons_k083 | CC BY-SA 4.0 | Donald Trung Quoc Don (Chữ Hán: 徵國單) - Wikimedia Commons - © | https://commons.wikimedia.org/wiki/File:Cees_van_der_Welle_Tweewielers_receipt,_Hillegersberg,_Rotterdam_(2020)_04.jpg |
| commons_k122 | CC BY-SA 4.0 | Solomon203 | https://commons.wikimedia.org/wiki/File:FEDS_Taipei_Baoqing_Store_shopping_receipt_20171103.jpg |
| commons_k123 | CC BY-SA 3.0 | Solomon203 | https://commons.wikimedia.org/wiki/File:FamilyMart_009770_69A_receipt_20120321.jpg |
| commons_k191 | CC BY-SA 4.0 | Hiqwm Wreop Uis | https://commons.wikimedia.org/wiki/File:HK_SKD_TKO_%E5%B0%87%E8%BB%8D%E6%BE%B3_Tseung_Kwan_O_%E5%9D%91%E5%8F%A3_Hang_Hau_%E6%9D%B1%E6%B8%AF%E5%9F%8E_East_Point_City_mall_shop_%E4%B8%8A%E6%B5%B7_%E8%AC%9D%E8%AC%9D%E5%84%82%E9%A4%90%E5%BB%B3_Shanghai_Xie_Xie_Nogn_Restaurant_bill_receipt_July_2021_SS2.jpg |
| commons_k192 | CC0 | EVOW Sahgyune Paiem KAASEI 02238 | https://commons.wikimedia.org/wiki/File:HK_SYP_%E8%A5%BF%E7%92%B0_Sai_Ying_Pun_%E5%BE%B7%E8%BC%94%E9%81%93%E8%A5%BF_308_Des_Voeux_Road_West_%E9%A3%9F%E7%A5%9E%E9%BA%97%E5%AE%AE%E9%85%92%E5%AE%B6_Chinese_Banquet_Seafood_Restaurant_bill_receipt_January_2026_N13P_02.jpg |
| commons_k243 | CC BY-SA 2.0 | 江東翰 | https://commons.wikimedia.org/wiki/File:KKMT_ticket_Kenting-Zuoying_NTD383_20161029.jpg |
| commons_k262 | CC BY-SA 4.0 | Donald Trung Quoc Don (Chữ Hán: 徵國單) - Wikimedia Commons - © | https://commons.wikimedia.org/wiki/File:Kruidvat_receipt,_Oude_Pekela_(2019)_02.jpg |
| commons_k070 | CC BY-SA 4.0 | MaryJoy.com | https://commons.wikimedia.org/wiki/File:California_fake_id_card_driver_license.jpg |
| commons_k091 | CC BY 2.0 | Nenad Stojkovic | https://commons.wikimedia.org/wiki/File:Close-up_of_a_plastic_card_with_a_number_in_a_woman%27s_hand._(51536305801).jpg |
| commons_k115 | CC BY-SA 3.0 | Solomon203 | https://commons.wikimedia.org/wiki/File:EVA_Air_Evergreen_card_2002-01_face.jpg |
| commons_k116 | CC BY-SA 3.0 | Solomon203 | https://commons.wikimedia.org/wiki/File:EVA_Air_Evergreen_card_2002-01_rear.jpg |
| commons_k183 | CC BY-SA 4.0 | Donald Trung Quoc Don (Chữ Hán: 徵國單) - Wikimedia Commons.(Wa | https://commons.wikimedia.org/wiki/File:H%26M_gift_card,_Winschoten_(2018)_01.jpg |
| commons_k184 | CC BY-SA 4.0 | Donald Trung Quoc Don (Chữ Hán: 徵國單) - Wikimedia Commons.(Wa | https://commons.wikimedia.org/wiki/File:H%26M_gift_card,_Winschoten_(2018)_02.jpg |
| commons_k254 | CC BY-SA 4.0 | Donald Trung Quoc Don (Chữ Hán: 徵國單) - Wikimedia Commons - © | https://commons.wikimedia.org/wiki/File:Kringloop_Winkel_Rotterdam_business_card,_Hillegersberg,_Rotterdam_(2021)_01.jpg |
| commons_k256 | CC BY-SA 4.0 | Donald Trung Quoc Don (Chữ Hán: 徵國單) - Wikimedia Commons - © | https://commons.wikimedia.org/wiki/File:Kringloop_Winkel_Rotterdam_business_card,_Hillegersberg,_Rotterdam_(2021)_03.jpg |
| commons_k282 | CC BY-SA 4.0 | Donald Trung Quoc Don (Chữ Hán: 徵國單) - Wikimedia Commons.(Wa | https://commons.wikimedia.org/wiki/File:Lotte_Members_card_issued_in_Hanoi_(2019)_01.jpg |
| commons_k352 | CC0 | Gregori-luxair | https://commons.wikimedia.org/wiki/File:Palau_National_ID_Card_-_eID.jpg |
| commons_k406 | CC BY-SA 4.0 | Donald Trung Quoc Don (Chữ Hán: 徵國單) - Wikimedia Commons - © | https://commons.wikimedia.org/wiki/File:Rocks%27_Texaco_and_Super_de_Boer_card,_Winschoten_(2020)_01.jpg |
| commons_k416 | CC BY-SA 4.0 | Donald Trung Quoc Don (Chữ Hán: 徵國單) - Wikimedia Commons.(Wa | https://commons.wikimedia.org/wiki/File:Schuurman_Schoenen_member_card_(2019)_01.jpg |
| commons_k478 | CC BY 2.0 | Tony Webster from Minneapolis, Minnesota, United States | https://commons.wikimedia.org/wiki/File:Whole_Foods_Market_Gift_Card_-_Example_of_recycled_birch_products_(41669107534).jpg |
| commons_k495 | CC BY-SA 4.0 | Donald Trung Quoc Don (Chữ Hán: 徵國單) - Wikimedia Commons.(Wa | https://commons.wikimedia.org/wiki/File:Zalando_gift_card_at_Plus_Veenstra,_Winschoten_(2018).jpg |
| commons_k011 | CC BY 2.0 | othree | https://commons.wikimedia.org/wiki/File:3_months_Evernote_Premium_gift_card_-_Evernote_Taiwan_User_Meetup_(6353586689).jpg |
| commons_k342 | CC BY 2.0 | Ethan Chan H C | https://commons.wikimedia.org/wiki/File:Nantou_Bus_Puli-Wushe_ticket_20081006.jpg |
| commons_k321 | CC BY-SA 4.0 | Donald Trung Quoc Don (Chữ Hán: 徵國單) - Wikimedia Commons - © | https://commons.wikimedia.org/wiki/File:Milo_receipt,_Winschoten_(2019)_01.jpg |
| commons_k437 | CC BY-SA 4.0 | Solomon203 | https://commons.wikimedia.org/wiki/File:TW_Wellcome_shopping_receipt_20150712.jpg |
| commons_k323 | CC BY-SA 4.0 | Donald Trung Quoc Don (Chữ Hán: 徵國單) - Wikimedia Commons - © | https://commons.wikimedia.org/wiki/File:Milo_receipt,_Winschoten_(2019)_03.jpg |
| commons_n009 | CC BY-SA 4.0 | Expensivegold2220 | https://commons.wikimedia.org/wiki/File:A_pink_bag_on_a_white_table.jpg |
| commons_n011 | CC BY 2.0 | Rawpixel Ltd | https://commons.wikimedia.org/wiki/File:Aerial_view_of_woman_using_computer_laptop_and_a_smartphone_on_wooden_table_(40640189245).jpg |
| commons_n013 | CC0 | Grovemade grovemade | https://commons.wikimedia.org/wiki/File:Apple_mouse_and_keyboard_(Unsplash).jpg |
| commons_n014 | CC0 | www.Pixel.la Free Stock Photos | https://commons.wikimedia.org/wiki/File:Apple-desk-working-technology_(24031281740).jpg |
| commons_n015 | CC BY-SA 3.0 | Horacio Cambeiro | https://commons.wikimedia.org/wiki/File:Argentine_Tirabuz%C3%B3n_pasta_stew_with_meat_sauce,_bread,_and_table_setting.jpg |
| commons_n016 | CC BY-SA 3.0 | Horacio Cambeiro | https://commons.wikimedia.org/wiki/File:Argentine_cappelletti_with_meat_sauce_and_grated_cheese.jpg |
| commons_n020 | CC BY-SA 3.0 | Horacio Cambeiro | https://commons.wikimedia.org/wiki/File:Baked_ham_and_cheese_empanadas_on_a_plate,_highlighting_the_%22repulgue%22_(crimping)_detail.jpg |
| commons_n026 | CC BY-SA 4.0 | Minja Klarić | https://commons.wikimedia.org/wiki/File:Bosnian_coffee_serving_on_a_outdoor_table_in_Blagaj-bs.jpg |
| commons_n034 | CC BY-SA 4.0 | Y2kcrazyjoker4 | https://commons.wikimedia.org/wiki/File:Chromecast-with-Google-TV-snow-color-on-wood-table.jpg |
| commons_n035 | CC BY 2.0 | Shixart1985 | https://commons.wikimedia.org/wiki/File:Clock_and_banana_on_a_table_with_a_smartphone_and_a_plant.jpg |
| commons_n037 | CC0 | Genaro35 | https://commons.wikimedia.org/wiki/File:Coffee_Cup_on_Modern_Table.jpg |
| commons_n038 | CC BY-SA 4.0 | Gabbybratcher | https://commons.wikimedia.org/wiki/File:Coffee_Table_book_stack.jpg |
| commons_n039 | CC BY 2.0 | Shixart1985 | https://commons.wikimedia.org/wiki/File:Coffee_cup_next_to_laptop_on_wooden_table_in_cozy_indoor_workspace_during_daytime.jpg |
| commons_n040 | CC BY-SA 2.0 | madame.furie | https://commons.wikimedia.org/wiki/File:Coffee_cups_on_a_table_with_ash_tray.jpg |
| commons_n046 | CC BY 2.0 | Shixart1985 | https://commons.wikimedia.org/wiki/File:Computer_keyboard,_smart_card_reader,_and_mouse_on_a_wooden_desk.jpg |
| commons_n048 | CC BY-SA 4.0 | Acabashi | https://commons.wikimedia.org/wiki/File:Copped_Hall_tea_table_mock-up_display,_Epping,_Essex,_England.jpg |
| commons_n058 | CC0 | Luke Chesser lukechesser | https://commons.wikimedia.org/wiki/File:Desk_Setup_(Unsplash).jpg |
| commons_n063 | CC BY 2.0 | Shixart1985 | https://commons.wikimedia.org/wiki/File:Doctor_working_at_a_desk_using_a_computer_mouse_and_keyboard_in_a_medical_office_setting.jpg |
| commons_n066 | CC BY 2.0 | Shixart1985 | https://commons.wikimedia.org/wiki/File:Dual_monitor_setup_in_a_gaming_room_with_keyboard_and_mouse_in_focus.jpg |
| commons_n068 | Public domain | Federal Bureau of Investigation | https://commons.wikimedia.org/wiki/File:EFTA00000884_-_Computer_workstation_featuring_a_laptop_keyboard_mouse_and_multiple_monitors_on_a_light-colored_desk.jpg |
| commons_n069 | Public domain | Federal Bureau of Investigation | https://commons.wikimedia.org/wiki/File:EFTA00000896_-_Modern_office_desk_with_a_glossy_red_surface_featuring_an_Apple_iMac_keyboard_mouse_two_landline_phones_and_various_office_supplies.jpg |
| commons_n070 | Public domain | Federal Bureau of Investigation | https://commons.wikimedia.org/wiki/File:EFTA00000924_-_Red_desk_features_an_Apple_iMac_white_keyboard_mouse_phone_sanitizer_and_a_passport_with_mountains_on_the_desktop.jpg |
| commons_n072 | Public domain | Federal Bureau of Investigation | https://commons.wikimedia.org/wiki/File:EFTA00001226_-_Turquoise_desk_with_an_Apple_iMac_keyboard_mouse_calendar_photo_frames_and_a_lamp_set_against_a_dimly_lit_room.jpg |
| commons_n076 | Public domain | Federal Bureau of Investigation | https://commons.wikimedia.org/wiki/File:EFTA00001895_-_Sleek_Apple_iMac_sits_on_a_wooden_desk_accompanied_by_a_keyboard_mouse_and_various_office_supplies_like_binoculars_and_a_lamp.jpg |
| commons_n077 | Public domain | Federal Bureau of Investigation | https://commons.wikimedia.org/wiki/File:EFTA00002895-Pool-House_-_Sleek_black_desk_holds_an_Apple_iMac_white_keyboard_and_mouse_orange_accessories_and_a_cap_with_a_comfortable_sofa_in_the_background.jpg |
| commons_n081 | CC BY-SA 4.0 | Acabashi | https://commons.wikimedia.org/wiki/File:Empty_breakfast_plate_Rose_Caf%C3%A9_Philip_Lane_Tottenham_London_England_01.jpg |
| commons_n084 | CC BY-SA 4.0 | Acabashi | https://commons.wikimedia.org/wiki/File:Finished_meal_empty_plate_at_Highgate_Cricket_Club,_Crouch_End,_angle_view.jpg |
| commons_n086 | CC BY 2.0 | Shixart1985 | https://commons.wikimedia.org/wiki/File:Fresh_coffee_served_in_a_glass_cup_on_a_wooden_table.jpg |
| commons_n088 | CC0 | Niklas Veenhuis niklasveenhuis | https://commons.wikimedia.org/wiki/File:Gadgets_on_a_desk_(Unsplash).jpg |
| commons_n089 | CC BY-SA 4.0 | Wolfmann | https://commons.wikimedia.org/wiki/File:Gammel_liten_skolepult_pult_skolebenk_Tre_Benk_stol_Lokk_Rom_under_bordplate_Grop_til_blekkhus_Maling_flasser_Old_small_wooden_school_room_bench_writing_desk_Storage_compartment_space_under_table_top_Porsgrunn_Norway_2020-01-14_1618.jpg |
| commons_n094 | CC0 | MartinThoma | https://commons.wikimedia.org/wiki/File:Glass-smartphone-table-2.jpg |
| commons_n003 | CC BY 2.0 | Shixart1985 | https://commons.wikimedia.org/wiki/File:A_black_espresso_machine_sits_on_a_wooden_table,_with_a_clear_glass_cup_filled_with_freshly_brewed_coffee.jpg |
| commons_n004 | CC BY 2.0 | Shixart1985 | https://commons.wikimedia.org/wiki/File:A_coffee_cup_featuring_intricate_latte_art_sits_on_a_wooden_table_next_to_an_open_laptop.jpg |
| commons_n005 | CC BY 2.0 | Nenad Stojkovic | https://commons.wikimedia.org/wiki/File:A_cup_of_coffee_on_an_office_table_with_a_woman_on_the_phone_laughing_in_a_blurry_background._(51537030534).jpg |
| commons_n010 | CC BY 2.0 | Shixart1985 | https://commons.wikimedia.org/wiki/File:A_woman_casually_sits_at_a_stylish_outdoor_table,_holding_a_drink_in_one_hand_and_checking_her_smartphone_with_the_other.jpg |
| commons_n103 | CC BY-SA 3.0 | Horacio Cambeiro | https://commons.wikimedia.org/wiki/File:Homemade_vanilla_sponge_cake_with_dark_chocolate_frosting_and_shredded_coconut.jpg |
| commons_n106 | CC0 | Alejandro Escamilla alejandroescamilla | https://commons.wikimedia.org/wiki/File:Iphone,_macbook_and_smartphone_on_a_table_(Unsplash).jpg |
| commons_n108 | CC BY 2.0 | Shoichi Iwashita | https://commons.wikimedia.org/wiki/File:Louis-vuitton-carteira-cartoes-vermelha-1200-1_(26801994123).jpg |
| commons_n119 | CC BY-SA 4.0 | Acabashi | https://commons.wikimedia.org/wiki/File:Milano%27s_Caf%C3%A9_breakfast_empty_plate_Russell_Street_Stroud_Gloucestershire_England.jpg |
| commons_n124 | CC BY 2.0 | Shixart1985 | https://commons.wikimedia.org/wiki/File:Morning_coffee_and_fresh_pastries_served_on_a_wooden_table_at_a_cozy_cafe_in_the_city.jpg |
| commons_n128 | CC BY 2.0 | Shixart1985 | https://commons.wikimedia.org/wiki/File:Old_book_and_coffee_on_a_wooden_table_in_the_kitchen.jpg |
| commons_n130 | CC0 | Jeff Sheldon ugmonk | https://commons.wikimedia.org/wiki/File:Overhead_desktop_workspace_(Unsplash).jpg |
| commons_n134 | CC BY-SA 2.0 | MadLab Manchester Digital Laboratory | https://commons.wikimedia.org/wiki/File:Periodic_table_cup_cakes.jpg |
| commons_n135 | CC BY 2.0 | Shixart1985 | https://commons.wikimedia.org/wiki/File:Person_serving_coffee_into_two_cups_at_a_wooden_table_indoors.jpg |
| commons_n136 | CC BY-SA 4.0 | Acabashi | https://commons.wikimedia.org/wiki/File:Picnic_table_at_Copped_Hall,_Epping,_Essex,_England.jpg |
| commons_n137 | CC BY-SA 4.0 | Ssamm T | https://commons.wikimedia.org/wiki/File:Picture_of_computer_desk.jpg |
| commons_n144 | CC BY 2.0 | Nenad Stojkovic | https://commons.wikimedia.org/wiki/File:Remote_control_and_popcorn_on_brown_table_closeup.jpg |
| commons_n152 | CC BY-SA 4.0 | Santeri Viinamäki | https://commons.wikimedia.org/wiki/File:Smartphone_with_case_cover_on_table.jpg |
| commons_n155 | CC BY-SA 4.0 | Bonani Bless | https://commons.wikimedia.org/wiki/File:Student_Wallet.jpg |
| commons_n158 | CC BY 2.0 | Matthew Paul Argall from Australia | https://commons.wikimedia.org/wiki/File:Table,_chair_and_coffee_cups_-_Flickr_-_Matthew_Paul_Argall.jpg |
| commons_n162 | CC BY 2.0 | Artem Beliaikin from Moscow, Russia | https://commons.wikimedia.org/wiki/File:The_cup_of_coffee_on_a_wooden_table_(47939081677).jpg |
| commons_n168 | CC BY-SA 4.0 | E4024 | https://commons.wikimedia.org/wiki/File:Turkish_coffee_on_a_gondola.jpg |
| commons_n172 | Public domain | Category:Government of the United States Virgin Islands | https://commons.wikimedia.org/wiki/File:USVI_IMG_5224_-_Stone_mermaid_lamp_with_a_beige_shade_sits_on_a_wooden_table_surrounded_by_remote_controls_and_a_phone.jpg |
| commons_n175 | CC BY 2.0 | Shixart1985 | https://commons.wikimedia.org/wiki/File:Warm_cup_of_coffee_on_a_table_at_a_cafe.jpg |
| commons_n153 | Public domain |  | https://commons.wikimedia.org/wiki/File:State_Gifts_Enameled_Smoking_Set.JPG |
| commons_n177 | CC BY 2.0 | Shixart1985 | https://commons.wikimedia.org/wiki/File:Warm_espresso_in_a_glass_with_coffee_capsules_scattered_on_a_wooden_table_in_a_cozy_kitchen_setting.jpg |
| commons_c003 | CC BY-SA 4.0 | Solomon203 | https://commons.wikimedia.org/wiki/File:2003_Fubon_Bank_credit_card_north_district_service_race_champion_20151023.jpg |
| commons_c022 | CC BY-SA 4.0 | Solomon203 | https://commons.wikimedia.org/wiki/File:CTBC_Bank_credit_card_customer_copy_20141025.jpg |
| commons_c023 | CC BY-SA 4.0 | Solomon203 | https://commons.wikimedia.org/wiki/File:CTBC_Bank_credit_card_customer_copy_20150620.jpg |
| commons_c029 | CC BY-SA 4.0 | Solomon203 | https://commons.wikimedia.org/wiki/File:CooMIC_ticket_booths_closed_20230603.jpg |
| commons_c033 | Public domain | Photo by T. Carter Ross; card design and logo, DC Public Lib | https://commons.wikimedia.org/wiki/File:DC_Public_Library_card.jpg |
| commons_c038 | CC BY-SA 4.0 | Solomon203 | https://commons.wikimedia.org/wiki/File:EVA_AIR_Boarding_Pass_Taipei-Singapore_Economy_Class_20160521a.jpg |
| commons_c040 | CC BY-SA 4.0 | Solomon203 | https://commons.wikimedia.org/wiki/File:EVA_Air_Boarding_Pass_Taipei-Macau_Economy_Class_20180525.jpg |
| commons_c053 | CC BY-SA 3.0 | そらみみ | https://commons.wikimedia.org/wiki/File:Fare_table_and_ticket_machines_of_Fukuoka_Municipal_Subway_in_Kaizuka_Station.JPG |
| commons_c056 | CC BY-SA 4.0 | Solomon203 | https://commons.wikimedia.org/wiki/File:Feng_Chia_University_student_ID_card_7293166948_rear.jpg |
| commons_c065 | CC BY-SA 3.0 | WSTPolls | https://commons.wikimedia.org/wiki/File:HK_Probationary_driving_licence_a.jpg |
| commons_c068 | CC BY-SA 2.0 | nakashi from Chofu, Tokyo, JAPAN | https://commons.wikimedia.org/wiki/File:Hankyu_Umeda_Station_ticket_machines_2009-08-13_(3817889669).jpg |
| commons_c071 | CC BY-SA 2.0 | M J Richardson | https://commons.wikimedia.org/wiki/File:How_will_you_get_around_without_a_licence%5E_-_geograph.org.uk_-_1270801.jpg |
| commons_c074 | CC BY-SA 4.0 | Donald Trung Quoc Don (Chữ Hán: 徵國單) - Wikimedia Commons.(Wa | https://commons.wikimedia.org/wiki/File:ING_Bank_Debit_card_(2018_model)_-_reverse.jpg |
| commons_c083 | CC BY-SA 4.0 | Solomon203 | https://commons.wikimedia.org/wiki/File:K7_Entertainment_logo_and_raffle_tickets_on_the_table_20230624.jpg |
| commons_c084 | CC BY-SA 4.0 | Solomon203 | https://commons.wikimedia.org/wiki/File:KKMT_Keelung_Station_timetable,_fares_and_ticket_window_20180211.jpg |
| commons_c108 | CC BY-SA 4.0 | FakirNL | https://commons.wikimedia.org/wiki/File:Library_Card_op_het_Valkhof_Festival_2023_01.jpg |
| commons_c109 | CC BY-SA 4.0 | FakirNL | https://commons.wikimedia.org/wiki/File:Library_Card_op_het_Valkhof_Festival_2023_02.jpg |
| commons_c113 | Public domain | Solomon203 | https://commons.wikimedia.org/wiki/File:MOTC_Driving_Licence_(cars)_20191215.jpg |
| commons_c116 | CC BY-SA 4.0 | Geoff Charles | https://commons.wikimedia.org/wiki/File:Mr_Hugh_Hughes_of_Blaenau_Ffestiniog_who_had_held_a_driving_licence_since_1910_(1471102).jpg |
| commons_c120 | CC BY-SA 4.0 | Solomon203 | https://commons.wikimedia.org/wiki/File:NTPC_Xiufeng_High_School_student_ID_card_20180521_face.jpg |
| commons_c121 | CC BY-SA 4.0 | Solomon203 | https://commons.wikimedia.org/wiki/File:NTPC_Xiufeng_High_School_student_ID_card_20180521_rear.jpg |
| commons_c122 | CC BY-SA 4.0 | Solomon203 | https://commons.wikimedia.org/wiki/File:NTU_Student_ID_7631589886_back.jpg |
| commons_c124 | CC BY-SA 4.0 | Solomon203 | https://commons.wikimedia.org/wiki/File:National_Ilan_University_student_ID_card_face_20181216.jpg |
| commons_c125 | CC BY-SA 4.0 | Solomon203 | https://commons.wikimedia.org/wiki/File:National_Ilan_University_student_ID_card_rear_20181216.jpg |
| commons_c126 | Public domain | Solomon203 | https://commons.wikimedia.org/wiki/File:National_Keelung_Girls%27_Senior_High_School_student_ID_card_20170216_face.jpg |
| commons_c127 | CC BY-SA 4.0 | Solomon203 | https://commons.wikimedia.org/wiki/File:National_Keelung_Girls%27_Senior_High_School_student_ID_card_20170216_rear.jpg |
| commons_c128 | CC BY-SA 4.0 | Solomon203 | https://commons.wikimedia.org/wiki/File:National_Taitung_University_student_ID_card_20190727_face.jpg |
| commons_c129 | CC BY-SA 4.0 | Solomon203 | https://commons.wikimedia.org/wiki/File:National_Taitung_University_student_ID_card_20190727_rear.jpg |
| commons_c136 | CC BY-SA 4.0 | Continentaleurope | https://commons.wikimedia.org/wiki/File:PAMA_BOV_Bank_card_01.jpg |
| commons_c137 | CC BY-SA 4.0 | Continentaleurope | https://commons.wikimedia.org/wiki/File:PAMA_BOV_Bank_card_02.jpg |
| commons_c138 | CC BY-SA 4.0 | Continentaleurope | https://commons.wikimedia.org/wiki/File:PAMA_BOV_Bank_card_03.jpg |
| commons_c141 | CC BY 3.0 | Solomon203 | https://commons.wikimedia.org/wiki/File:Qsquare_credit_card_receipt_by_Taiwan_Cooperative_Bank_2011-06-04.jpg |
| commons_c146 | CC BY 3.0 | Solomon203 | https://commons.wikimedia.org/wiki/File:ROC_National_Central_Library_membership_card_20050531_face.jpg |
| commons_c147 | CC BY 3.0 | Solomon203 | https://commons.wikimedia.org/wiki/File:ROC_National_Central_Library_membership_card_20050531_rear.jpg |
| commons_c149 | CC BY 4.0 | VulcanSphere | https://commons.wikimedia.org/wiki/File:Receipt_from_Lawson_in_South_Tangerang,_Indonesia_with_QRIS_CPM_(2025-09-02).jpg |
| commons_c153 | CC BY-SA 3.0 | Audrius Meskauskas (Audriusa) | https://commons.wikimedia.org/wiki/File:ReceiptSwiss.jpg |
| commons_c172 | CC BY-SA 4.0 | Solomon203 | https://commons.wikimedia.org/wiki/File:Ta_Chong_Commercial_Bank_business_card_20150203.jpg |
| commons_c178 | CC BY-SA 4.0 | Solomon203 | https://commons.wikimedia.org/wiki/File:The_Chinese_Bank_Mike_Center_Xindian_Branch_business_card_20170707.jpg |
| commons_c182 | CC BY-SA 4.0 | Solomon203 | https://commons.wikimedia.org/wiki/File:Tigerair_Taiwan_Boarding_Pass_IT231_Economy_Class_20191112.jpg |
| commons_c187 | CC BY-SA 4.0 | 王偉 | https://commons.wikimedia.org/wiki/File:UNI_Air_Boarding_Pass_Taitung-Songshan_20170723.jpg |
| commons_c200 | CC BY-SA 4.0 | wil540 | https://commons.wikimedia.org/wiki/File:07192023_WMNYC_card_test_Jim_2.jpg |
| commons_c210 | CC BY 4.0 | R. Henrik Nilsson | https://commons.wikimedia.org/wiki/File:1953_SJ_Sweden_Edmondson_supplement_train_ticket_outbound_Gothenburg_Sweden_view_1.jpg |
| commons_c211 | CC BY 4.0 | R. Henrik Nilsson | https://commons.wikimedia.org/wiki/File:1953_SJ_Sweden_Edmondson_supplement_train_ticket_outbound_Gothenburg_Sweden_view_2.jpg |
| commons_c213 | CC BY 4.0 | Aykhan Zayedzadeh | https://commons.wikimedia.org/wiki/File:1992_Azerbaijan_250_manat_banknote,_back.jpg |
| commons_c214 | CC BY 4.0 | Aykhan Zayedzadeh | https://commons.wikimedia.org/wiki/File:1992_Azerbaijan_250_manat_banknote,_face.jpg |

MIDV-2020 pictures by id:

midv_alb_id_12, midv_alb_id_13, midv_alb_id_15, midv_alb_id_10, midv_alb_id_31, midv_alb_id_37, midv_alb_id_46, midv_alb_id_45, midv_alb_id_43, midv_alb_id_51, midv_alb_id_56, midv_alb_id_99, midv_alb_id_90, midv_alb_id_93, midv_alb_id_23, midv_alb_id_24, midv_alb_id_25, midv_alb_id_82, midv_alb_id_85, midv_alb_id_73, midv_alb_id_64, midv_alb_id_66, midv_fin_id_10, midv_fin_id_11, midv_fin_id_01, midv_fin_id_05, midv_fin_id_38, midv_fin_id_35, midv_fin_id_42, midv_fin_id_44, midv_fin_id_48, midv_fin_id_57, midv_fin_id_51, midv_fin_id_92, midv_fin_id_91, midv_fin_id_96, midv_fin_id_25, midv_fin_id_21, midv_fin_id_27, midv_fin_id_77, midv_fin_id_89, midv_fin_id_72, midv_fin_id_63, midv_fin_id_69, midv_grc_passport_06, midv_grc_passport_13, midv_grc_passport_14, midv_grc_passport_17, midv_grc_passport_31, midv_grc_passport_36, midv_grc_passport_44, midv_grc_passport_48, midv_grc_passport_43, midv_grc_passport_52, midv_grc_passport_58, midv_grc_passport_96, midv_grc_passport_91, midv_grc_passport_92, midv_grc_passport_22, midv_grc_passport_25, midv_grc_passport_24, midv_grc_passport_85, midv_grc_passport_77, midv_grc_passport_72, midv_grc_passport_69, midv_grc_passport_66, midv_grc_passport_37, midv_grc_passport_38, midv_grc_passport_35, midv_grc_passport_27, midv_grc_passport_28, midv_grc_passport_26, midv_alb_id_03, midv_grc_passport_19, midv_grc_passport_74, midv_grc_passport_80
