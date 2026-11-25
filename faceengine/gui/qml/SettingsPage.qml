import QtQuick
import QtQuick.Controls.Basic
import "."

Item {
    id: page
    readonly property var s: backend.settings
    readonly property var st: backend.stats
    readonly property var vid: backend.video
    signal importVideo()
    function friendly(d) {
        if (!d) return "—"
        if (d.indexOf("NPU") >= 0) return "Intel AI Boost NPU · OpenVINO"
        if (d.indexOf("GPU.0") >= 0) return "Intel Graphics · OpenVINO"
        if (d.indexOf("trt") >= 0) return "RTX A500 · TensorRT FP16"
        if (d.indexOf("cuda") >= 0) return "RTX A500 · CUDA"
        if (d === "off") return "Off"
        return "CPU"
    }

    PageHeader {
        id: header
        anchors.left: parent.left
        anchors.right: parent.right
        title: "Settings"
    }

    Flickable {
        anchors.top: header.bottom
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        contentHeight: col.implicitHeight + 40
        clip: true
        ScrollBar.vertical: ScrollBar { policy: ScrollBar.AsNeeded }

        Column {
            id: col
            width: Math.min(640, parent.width - 48)
            anchors.horizontalCenter: parent.horizontalCenter
            spacing: 22

            SettingsGroup {
                title: "Camera"
                Repeater {
                    model: backend.cameras
                    delegate: SettingRow {
                        icon: "camera"
                        label: modelData.name
                        detail: modelData.current ? (page.st.cameraRes || "") + " · detector input " + (page.st.detInput || "") : ""
                        Row {
                            spacing: 8
                            Spinner { visible: page.st.switching === true && !modelData.current; width: 16; height: 16; anchors.verticalCenter: parent.verticalCenter }
                            Rectangle {
                                visible: modelData.current
                                width: 22; height: 22; radius: 11
                                color: Theme.green
                                Icon { anchors.centerIn: parent; name: "check"; size: 14; stroke: 2.4; color: "white" }
                            }
                            MacButton {
                                visible: !modelData.current
                                text: "Use"
                                small: true
                                onClicked: backend.setCamera(modelData.source)
                            }
                        }
                    }
                }
                SettingRow {
                    icon: "live"; label: "Network stream"
                    detail: "An RTSP or HTTP video address, for example rtsp://192.168.1.20:554/stream"
                    Row {
                        spacing: 8
                        MacField {
                            id: streamField
                            width: 250
                            placeholderText: "rtsp://…"
                            text: page.s.source && page.s.source.indexOf("://") > 0 ? page.s.source : ""
                            onAccepted: backend.setCamera(text)
                        }
                        MacButton { text: "Connect"; onClicked: backend.setCamera(streamField.text) }
                    }
                }
                SettingRow {
                    icon: "film"; label: "Video file"
                    detail: page.vid.active
                            ? "Playing " + (page.vid.name || "") + ". People in it are recognised, learned and grouped exactly as on the camera."
                            : "Play a recording and watch it being recognised in real time. People in it are learned and grouped exactly as on the camera. You can also drop a video onto the window."
                    Row {
                        spacing: 8
                        MacButton {
                            visible: page.vid.active === true
                            text: "Back to camera"
                            onClicked: backend.backToCamera()
                        }
                        MacButton { icon: "film"; text: "Import…"; onClicked: page.importVideo() }
                    }
                }
                SettingRow {
                    icon: "camera"; label: "Long-range mode"
                    detail: "Captures at 1440p if the camera can: faces stay recognisable about a third farther away, at a lower frame rate."
                    MacSwitch { checked: page.s.long_range === true; onToggled: (v) => backend.setSetting("long_range", v) }
                }
                SettingRow {
                    icon: "camera"; label: "Mirror camera"
                    detail: "Show built-in and USB cameras like a mirror."
                    MacSwitch { checked: page.s.mirror; onToggled: (v) => backend.setSetting("mirror", v) }
                }
            }

            SettingsGroup {
                title: "Recognition"
                SettingRow {
                    icon: "face"; label: "Strictness"
                    detail: "How sure the engine must be before putting a name on someone."
                    Segmented {
                        options: ["Relaxed", "Balanced", "Strict"]
                        current: ["relaxed", "balanced", "strict"].indexOf(page.s.strictness)
                        onPicked: (i) => backend.setSetting("strictness", ["relaxed", "balanced", "strict"][i])
                    }
                }
                SettingRow {
                    id: bodyRow
                    readonly property var models: ["yolo26m-pose", "yolo26l-pose", "yolo26x-pose"]
                    readonly property var notes: [
                        "Fast: the lightest model, for a busy GPU.",
                        "Accurate (default): finds people further away and in harder poses.",
                        "Max: the largest model. Best detection, but costs frame rate on this laptop."]
                    readonly property var swap: (backend.stats && backend.stats.bodySwap) || ({})
                    readonly property int current: Math.max(0, models.indexOf(page.s.yolo_model || "yolo26l-pose"))
                    icon: "walk"; label: "Body detector"
                    detail: swap.state === "building"
                            ? "Switching… the first time a size is used it is downloaded and built for the GPU, which takes a few minutes. Detection keeps running meanwhile."
                            : swap.state === "error"
                              ? "Couldn't switch: " + (swap.msg || "see the log") + ". The previous detector is still in use."
                              : notes[current]
                    Segmented {
                        options: ["Fast", "Accurate", "Max"]
                        current: bodyRow.current
                        onPicked: (i) => backend.setSetting("yolo_model", bodyRow.models[i])
                    }
                }
                SettingRow {
                    icon: "walk"; label: "Re-identify by appearance"
                    detail: "Remember people by their clothing when their face isn't visible."
                    MacSwitch { checked: page.s.use_reid; onToggled: (v) => backend.setSetting("use_reid", v) }
                }
            }

            SettingsGroup {
                title: "Learning"
                SettingRow {
                    icon: "brain"; label: "Keep improving known people"
                    detail: "Adds new, useful photos of recognised people. Stops once every angle is covered; afterwards only clearly better photos replace weaker ones."
                    MacSwitch { checked: page.s.learn_known; onToggled: (v) => backend.setSetting("learn_known", v) }
                }
                SettingRow {
                    icon: "unknown"; label: "Group unknown faces"
                    detail: "Collects good photos of people it doesn't know and groups them so you can name them in Unknown People."
                    MacSwitch { checked: page.s.group_unknowns; onToggled: (v) => backend.setSetting("group_unknowns", v) }
                }
            }

            SettingsGroup {
                title: "Photo quality"
                SettingRow {
                    icon: "sparkle"; label: "Review stored photos"
                    detail: page.st.auditRunning
                            ? "Checking " + (page.st.auditDone || 0) + " of " + (page.st.auditTotal || 0) + " photos…"
                            : (page.st.auditResult || "Re-checks every saved photo for blur, covered faces, closed eyes, cut-off faces and other people, and removes the bad ones.")
                    Row {
                        spacing: 8
                        Spinner { visible: page.st.auditRunning === true; width: 16; height: 16; anchors.verticalCenter: parent.verticalCenter }
                        MacButton {
                            text: page.st.auditRunning ? "Reviewing…" : "Review now"
                            enabled: !page.st.auditRunning
                            opacity: enabled ? 1 : 0.5
                            onClicked: backend.runAudit()
                        }
                    }
                }
                SettingRow {
                    icon: "info"; label: "How photos are judged"
                    detail: "Only clear, uncovered, open-eyed, sharp, fully visible faces are kept, ranked by a learned recognition-utility model (eDifFIQA). Each head angle has a limit, so collection stops once a profile is complete; after that only clearly better photos replace weaker ones."
                }
            }

            SettingsGroup {
                title: "Display"
                SettingRow {
                    icon: "eye"; label: "Show face boxes"
                    MacSwitch { checked: page.s.show_faces; onToggled: (v) => backend.setSetting("show_faces", v) }
                }
                SettingRow {
                    icon: "unknown"; label: "Show unknown people"
                    detail: "Draw boxes for people who haven't been identified."
                    MacSwitch { checked: page.s.show_unknown; onToggled: (v) => backend.setSetting("show_unknown", v) }
                }
            }

            SettingsGroup {
                title: "Events & service"
                SettingRow {
                    icon: "bell"; label: "Event log"
                    detail: "Records who comes and goes, doors, places and activities (Events page, data/events). Takes effect after restart."
                    MacSwitch { checked: page.s.events_enable === true; onToggled: (v) => backend.setSetting("events_enable", v) }
                }
                SettingRow {
                    icon: "cube"; label: "Object detector"
                    detail: {
                        var sc = svc.state.scene || {}
                        var t = sc.state === "ok" ? "Running" : sc.state === "off" ? "Off" : (sc.state || "Off")
                        return t + (sc.deviceLabel ? " · " + sc.deviceLabel : "") + (sc.hz ? " · " + sc.hz.toFixed(1) + " Hz" : "")
                               + ". Finds doors, furniture and the things on the Objects page."
                    }
                    MacSwitch { checked: page.s.scene_enable === true; onToggled: (v) => backend.setSetting("scene_enable", v) }
                }
                SettingRow {
                    icon: "door"; label: "Show places on Live"
                    MacSwitch { checked: page.s.show_zones === true; onToggled: (v) => backend.setSetting("show_zones", v) }
                }
                SettingRow {
                    icon: "cube"; label: "Show objects on Live"
                    MacSwitch { checked: page.s.show_objects === true; onToggled: (v) => backend.setSetting("show_objects", v) }
                }
                SettingRow {
                    icon: "live"; label: "Web viewer"
                    detail: svc.state.webUrl ? "Open " + svc.state.webUrl + " in a browser on this computer."
                                              : "The camera and the event feed in a browser on this computer."
                    Row {
                        spacing: 8
                        MacButton {
                            visible: (svc.state.webUrl || "") !== ""
                            small: true; text: "Open"
                            anchors.verticalCenter: parent.verticalCenter
                            onClicked: Qt.openUrlExternally(svc.state.webUrl)
                        }
                        MacSwitch { checked: page.s.http_enable === true; anchors.verticalCenter: parent.verticalCenter
                                    onToggled: (v) => backend.setSetting("http_enable", v) }
                    }
                }
                SettingRow {
                    icon: "bell"; label: "Notifications dry-run"
                    detail: "Rules write what they would send to the log instead of sending it."
                    MacSwitch { checked: page.s.notify_dry_run === true; onToggled: (v) => backend.setSetting("notify_dry_run", v) }
                }
                SettingRow {
                    icon: "film"; label: "Event files"
                    detail: "One file per day, kept for a few weeks."
                    MacButton { text: "Open events folder"; onClicked: Qt.openUrlExternally(svc.eventsFolder()) }
                }
            }

            SettingsGroup {
                title: "Activities"
                visible: svc.plugins.length > 0
                Repeater {
                    model: svc.plugins
                    delegate: SettingRow {
                        icon: "walk"
                        label: modelData.title
                        detail: {
                            var d = modelData.pending ? "Takes effect after restart"
                                  : modelData.state === "disabled" ? "Stopped after errors" + (modelData.reason ? ": " + modelData.reason : "")
                                  : modelData.state === "inactive" ? "Waiting: " + (modelData.reason || "needs an object it can't see")
                                  : modelData.state === "decimated" ? "Running less often (busy)"
                                  : modelData.enabled ? "On" : "Off"
                            return d + (modelData.builtin ? "" : " · plugin")
                        }
                        MacSwitch { checked: modelData.enabled; onToggled: (v) => svc.setPluginEnabled(modelData.name, v) }
                    }
                }
            }

            SettingsGroup {
                title: "Hardware"
                Repeater {
                    model: [
                        { n: "Person detection + pose", m: "YOLO26m-pose", k: "person", v: page.st.person },
                        { n: "Face detection", m: "SCRFD-10G", k: "face det", v: page.st.face },
                        { n: "Face recognition", m: "AdaFace IR-101", k: "adaface", v: page.st.recog },
                        { n: "Face recognition (fused)", m: "ArcFace R100", k: "arcface", v: page.st.recog },
                        { n: "Body re-identification", m: "OSNet-AIN", k: "reid", v: page.st.reid },
                        { n: "Photo quality + occlusion", m: "eDifFIQA(L) · OFIQ occlusion", k: "quality", v: page.st.curatorMs },
                        { n: "Face parts (eyes)", m: "BiSeNet face parser", k: "parser", v: page.st.curatorMs },
                        { n: "Objects, doors + furniture", m: "YOLOE open vocabulary", k: "scene", v: 0 }
                    ]
                    delegate: SettingRow {
                        icon: "chip"
                        label: modelData.n
                        detail: modelData.m
                        Text {
                            text: page.friendly(page.st.devices ? page.st.devices[modelData.k] : "")
                            font.family: Theme.font; font.pixelSize: 12; font.weight: Font.Medium
                            color: Theme.secondary
                        }
                    }
                }
            }

            SettingsGroup {
                title: "About"
                SettingRow {
                    icon: "info"; label: "Face Engine"
                    detail: "Recognition accuracy on LFW: 99.70% (AdaFace + ArcFace fusion). All processing stays on this computer."
                    Text {
                        text: (page.st.named || 0) + " people · " + (page.st.unnamed || 0) + " unnamed"
                        font.family: Theme.font; font.pixelSize: 12
                        color: Theme.secondary
                    }
                }
            }
        }
    }
}
