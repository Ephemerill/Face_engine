import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import QtQuick.Effects
import "."

// Person detail: name, recognition-profile coverage (head-pose grid), learning verdicts, photos, actions.
Popup {
    id: sheet
    property int ident: 0
    property var p: ({})
    property bool confirmDelete: false
    signal guideRequested()
    parent: Overlay.overlay
    anchors.centerIn: parent
    width: Math.min(660, parent ? parent.width - 80 : 660)
    height: Math.min(720, parent ? parent.height - 80 : 720)
    padding: 0
    modal: true
    focus: true
    closePolicy: Popup.CloseOnEscape | Popup.CloseOnPressOutside

    function show(id) { ident = id; refresh(); nameField.text = p.unnamed ? "" : (p.name || ""); confirmDelete = false; open() }
    function refresh() {
        if (ident <= 0) return
        p = backend.person(ident)
        if (!p.id && opened) { close(); return }
        // the field is filled here, not bound: a binding would wipe what is being typed at every refresh
        if (!nameField.activeFocus) nameField.text = p.unnamed ? "" : (p.name || "")
    }
    Connections { target: backend; function onGalleryChanged() { if (sheet.opened) sheet.refresh() } }

    Overlay.modal: Rectangle { color: Theme.scrim }
    enter: Transition {
        NumberAnimation { property: "opacity"; from: 0; to: 1; duration: 180 }
        NumberAnimation { property: "scale"; from: 0.95; to: 1; duration: 260; easing.type: Easing.OutCubic }
    }
    exit: Transition {
        NumberAnimation { property: "opacity"; from: 1; to: 0; duration: 140 }
        NumberAnimation { property: "scale"; from: 1; to: 0.97; duration: 140 }
    }
    background: Item {
        RectangularShadow { anchors.fill: bg; radius: bg.radius; blur: 48; offset.y: 18; color: Theme.shadow }
        Rectangle { id: bg; anchors.fill: parent; radius: 16; color: Theme.window; border.width: 0.5; border.color: Theme.hairline }
    }

    readonly property var verdicts: [
        { k: "kept", n: "Kept", c: Theme.green },
        { k: "upgrade", n: "Upgraded", c: Theme.accent },
        { k: "redundant", n: "Already known", c: Theme.gray },
        { k: "saturated", n: "Angle full", c: Theme.purple },
        { k: "blurry", n: "Blurry / cut off", c: Theme.orange },
        { k: "occluded", n: "Hand or object", c: "#FF6482" },
        { k: "eyesClosed", n: "Eyes closed", c: "#64D2FF" },
        { k: "crowded", n: "Another face", c: "#AC8E68" },
        { k: "inconsistent", n: "Inconsistent", c: Theme.red },
        { k: "removed", n: "Removed in review", c: Theme.tertiary }
    ]
    readonly property var caps: [3, 5, 3, 5, 8, 5, 3, 5, 3]

    contentItem: Item {
        Flickable {
            id: fl
            anchors.fill: parent
            anchors.bottomMargin: footer.height
            contentHeight: col.implicitHeight + 40
            clip: true
            ScrollBar.vertical: ScrollBar { policy: ScrollBar.AsNeeded }

            Column {
                id: col
                x: 28
                y: 26
                width: fl.width - 56
                spacing: 22

                // ---------------- header
                Row {
                    spacing: 18
                    Avatar {
                        size: 88
                        tid: sheet.p.avatar || 0
                        name: sheet.p.name || ""
                        tint: sheet.p.color || Theme.accent
                        ring: sheet.p.strength !== undefined ? sheet.p.strength : -1
                        ringColor: (sheet.p.strength || 0) >= 0.85 ? Theme.green : (sheet.p.color || Theme.accent)
                    }
                    Column {
                        anchors.verticalCenter: parent.verticalCenter
                        spacing: 6
                        width: col.width - 106
                        TextField {
                            id: nameField
                            width: parent.width
                            placeholderText: "Add a name"
                            placeholderTextColor: Theme.accent
                            font.family: Theme.font
                            font.pixelSize: 22
                            font.weight: Font.Bold
                            color: Theme.text
                            leftPadding: 6
                            selectionColor: Theme.accent
                            background: Rectangle {
                                radius: 7
                                color: nameField.activeFocus ? Theme.field : (nhh.hovered ? Theme.hover : "transparent")
                                border.width: nameField.activeFocus ? 1 : 0
                                border.color: Theme.accent
                            }
                            HoverHandler { id: nhh }
                            onAccepted: { backend.nameIdentity(sheet.ident, text); focus = false }
                        }
                        Text {
                            leftPadding: 6
                            text: (sheet.p.unnamed ? "Unnamed · " : "") + (sheet.p.count || 0) + " photos · seen " + (sheet.p.lastSeen || "")
                            font.family: Theme.font; font.pixelSize: 13
                            color: Theme.secondary
                        }
                    }
                }

                // ---------------- profile: coverage + learning
                RowLayout {
                    width: parent.width
                    spacing: 14

                    Rectangle {   // coverage
                        Layout.fillWidth: true
                        Layout.preferredHeight: 238
                        radius: 12
                        color: Theme.group
                        Column {
                            anchors.fill: parent
                            anchors.margins: 16
                            spacing: 10
                            Row {
                                width: parent.width
                                Text {
                                    text: "Recognition profile"
                                    font.family: Theme.font; font.pixelSize: 13; font.weight: Font.DemiBold
                                    color: Theme.text
                                }
                                Item { width: parent.width - 196; height: 1 }
                                Text {
                                    text: Math.round((sheet.p.strength || 0) * 100) + "%"
                                    font.family: Theme.font; font.pixelSize: 13; font.weight: Font.Bold
                                    color: (sheet.p.strength || 0) >= 0.85 ? Theme.green : Theme.accent
                                }
                            }
                            Row {
                                spacing: 10
                                Column {   // pitch labels
                                    spacing: 6
                                    topPadding: 2
                                    Repeater {
                                        model: ["Up", "Level", "Down"]
                                        delegate: Text {
                                            height: 38; verticalAlignment: Text.AlignVCenter
                                            width: 34; horizontalAlignment: Text.AlignRight
                                            text: modelData
                                            font.family: Theme.font; font.pixelSize: 11
                                            color: Theme.tertiary
                                        }
                                    }
                                }
                                Column {
                                    spacing: 4
                                    Grid {
                                        columns: 3
                                        spacing: 6
                                        Repeater {
                                            model: 9
                                            delegate: Rectangle {
                                                readonly property int n: sheet.p.coverage ? sheet.p.coverage[index] : 0
                                                readonly property real fillr: Math.min(1, n / sheet.caps[index])
                                                width: 54; height: 38; radius: 8
                                                color: Qt.rgba(Theme.accent.r, Theme.accent.g, Theme.accent.b,
                                                               0.08 + 0.72 * fillr)
                                                Behavior on color { ColorAnimation { duration: Theme.slow } }
                                                border.width: index === 4 ? 1.5 : 0
                                                border.color: Qt.rgba(Theme.accent.r, Theme.accent.g, Theme.accent.b, 0.6)
                                                Text {
                                                    anchors.centerIn: parent
                                                    text: n + "/" + sheet.caps[index]
                                                    font.family: Theme.font; font.pixelSize: 11; font.weight: Font.DemiBold
                                                    color: fillr > 0.55 ? "white" : Theme.secondary
                                                }
                                            }
                                        }
                                    }
                                    Row {
                                        spacing: 6
                                        Repeater {
                                            model: ["Left", "Front", "Right"]
                                            delegate: Text {
                                                width: 54; horizontalAlignment: Text.AlignHCenter
                                                text: modelData
                                                font.family: Theme.font; font.pixelSize: 11
                                                color: Theme.tertiary
                                            }
                                        }
                                    }
                                }
                            }
                            Text {
                                width: parent.width
                                wrapMode: Text.WordWrap
                                text: "Views from more angles make recognition robust. Full angles only accept clearly better photos."
                                font.family: Theme.font; font.pixelSize: 11
                                color: Theme.secondary
                                lineHeight: 1.15
                            }
                        }
                    }

                    Rectangle {   // learning verdicts
                        Layout.fillWidth: true
                        Layout.preferredHeight: Math.max(238, verdictCol.implicitHeight + 32)
                        radius: 12
                        color: Theme.group
                        Column {
                            id: verdictCol
                            anchors.fill: parent
                            anchors.margins: 16
                            spacing: 9
                            Text {
                                text: "Sample judgement"
                                font.family: Theme.font; font.pixelSize: 13; font.weight: Font.DemiBold
                                color: Theme.text
                            }
                            Text {
                                text: (sheet.p.seen || 0) + " photos considered"
                                font.family: Theme.font; font.pixelSize: 12
                                color: Theme.secondary
                            }
                            Row {   // stacked bar
                                width: parent.width
                                height: 8
                                Repeater {
                                    model: sheet.verdicts
                                    delegate: Rectangle {
                                        readonly property int v: sheet.p[modelData.k] || 0
                                        readonly property int tot: Math.max(1, sheet.verdicts.reduce(function (a, x) { return a + (sheet.p[x.k] || 0) }, 0))
                                        width: parent.width * v / tot
                                        height: 8
                                        color: modelData.c
                                        Behavior on width { NumberAnimation { duration: Theme.slow; easing.type: Easing.OutCubic } }
                                    }
                                }
                                layer.enabled: true
                                layer.effect: MultiEffect {
                                    maskEnabled: true
                                    maskSource: barMask
                                }
                            }
                            Item {
                                id: barMask
                                width: parent.width; height: 8
                                layer.enabled: true
                                visible: false
                                Rectangle { anchors.fill: parent; radius: 4 }
                            }
                            Grid {
                                columns: 2
                                columnSpacing: 14
                                rowSpacing: 7
                                width: parent.width
                                Repeater {
                                    model: sheet.verdicts
                                    delegate: Row {
                                        spacing: 7
                                        width: (parent.width - 14) / 2
                                        Rectangle { width: 8; height: 8; radius: 4; color: modelData.c; anchors.verticalCenter: parent.verticalCenter }
                                        Text {
                                            text: modelData.n
                                            font.family: Theme.font; font.pixelSize: 12
                                            color: Theme.secondary
                                            width: parent.width - 50
                                            elide: Text.ElideRight
                                        }
                                        Text {
                                            text: sheet.p[modelData.k] || 0
                                            font.family: Theme.font; font.pixelSize: 12; font.weight: Font.DemiBold
                                            color: Theme.text
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // ---------------- photos
                Column {
                    width: parent.width
                    spacing: 10
                    Text {
                        text: "Photos used for recognition"
                        font.family: Theme.font; font.pixelSize: 13; font.weight: Font.DemiBold
                        color: Theme.text
                    }
                    Flow {
                        width: parent.width
                        spacing: 8
                        Repeater {
                            model: sheet.p.templates || []
                            delegate: Item {
                                width: 76; height: 76
                                Image {
                                    id: chip
                                    anchors.fill: parent
                                    source: "image://faces/t/" + modelData.tid
                                    sourceSize: Qt.size(112, 112)
                                    asynchronous: true
                                    mipmap: true
                                    visible: false
                                }
                                Item {
                                    id: cmask
                                    anchors.fill: parent
                                    layer.enabled: true
                                    visible: false
                                    Rectangle { anchors.fill: parent; radius: 12 }
                                }
                                MultiEffect {
                                    anchors.fill: parent
                                    source: chip
                                    maskEnabled: true
                                    maskSource: cmask
                                    opacity: chip.status === Image.Ready ? 1 : 0
                                    Behavior on opacity { NumberAnimation { duration: Theme.normal } }
                                }
                                HoverHandler { id: ph }
                                Rectangle {   // quality badge
                                    anchors.left: parent.left
                                    anchors.bottom: parent.bottom
                                    anchors.margins: 4
                                    height: 16; width: qt.implicitWidth + 8; radius: 5
                                    color: "#AA000000"
                                    opacity: ph.hovered ? 1 : 0
                                    Behavior on opacity { NumberAnimation { duration: Theme.fast } }
                                    Text { id: qt; anchors.centerIn: parent; text: "quality " + Math.round(modelData.q * 100); color: "white"; font.family: Theme.font; font.pixelSize: 10 }
                                }
                                Rectangle {   // remove
                                    anchors.right: parent.right
                                    anchors.top: parent.top
                                    anchors.margins: 4
                                    width: 20; height: 20; radius: 10
                                    color: rm.containsMouse ? Theme.red : "#AA000000"
                                    opacity: ph.hovered ? 1 : 0
                                    Behavior on opacity { NumberAnimation { duration: Theme.fast } }
                                    Icon { anchors.centerIn: parent; name: "close"; size: 12; stroke: 2.2; color: "white" }
                                    MouseArea { id: rm; anchors.fill: parent; hoverEnabled: true; cursorShape: Qt.PointingHandCursor
                                        onClicked: backend.removeTemplate(modelData.tid) }
                                }
                            }
                        }
                    }
                }
            }
        }

        // ---------------- footer
        Rectangle {
            id: footer
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.bottom: parent.bottom
            height: 60
            color: "transparent"
            Rectangle { anchors.top: parent.top; width: parent.width; height: 1; color: Theme.separator }
            Row {
                anchors.left: parent.left
                anchors.leftMargin: 20
                anchors.verticalCenter: parent.verticalCenter
                spacing: 8
                MacButton {
                    kind: "destructive"
                    icon: "trash"
                    text: sheet.confirmDelete ? "Click again to delete" : "Delete"
                    onClicked: {
                        if (sheet.confirmDelete) { backend.deleteIdentity(sheet.ident); sheet.close() }
                        else { sheet.confirmDelete = true; resetTimer.restart() }
                    }
                    Timer { id: resetTimer; interval: 3000; onTriggered: sheet.confirmDelete = false }
                }
                MacButton {
                    icon: "merge"
                    text: "Merge into…"
                    onClicked: { mergeMenu.people = backend.namedPeople().filter(function (x) { return x.id !== sheet.ident }); mergeMenu.open() }
                    Popup {
                        id: mergeMenu
                        property var people: []
                        y: -height - 6
                        width: 240
                        padding: 6
                        background: Item {
                            RectangularShadow { anchors.fill: mbg; radius: mbg.radius; blur: 20; offset.y: 6; color: Theme.shadow }
                            Rectangle { id: mbg; anchors.fill: parent; radius: 10; color: Theme.card; border.width: 0.5; border.color: Theme.hairline }
                        }
                        enter: Transition { NumberAnimation { property: "opacity"; from: 0; to: 1; duration: 120 } }
                        contentItem: Column {
                            spacing: 1
                            Text {
                                visible: mergeMenu.people.length === 0
                                padding: 8
                                text: "No named people to merge into"
                                font.family: Theme.font; font.pixelSize: 12
                                color: Theme.secondary
                            }
                            Repeater {
                                model: mergeMenu.people
                                delegate: Rectangle {
                                    width: 228; height: 34; radius: 7
                                    color: mi.containsMouse ? Theme.accent : "transparent"
                                    Row {
                                        anchors.left: parent.left; anchors.leftMargin: 6
                                        anchors.verticalCenter: parent.verticalCenter
                                        spacing: 9
                                        Avatar { size: 24; tid: modelData.avatar; name: modelData.name; anchors.verticalCenter: parent.verticalCenter }
                                        Text { text: modelData.name; color: mi.containsMouse ? "white" : Theme.text
                                            font.family: Theme.font; font.pixelSize: 13; anchors.verticalCenter: parent.verticalCenter }
                                    }
                                    MouseArea { id: mi; anchors.fill: parent; hoverEnabled: true
                                        onClicked: { backend.merge(sheet.ident, modelData.id); mergeMenu.close(); sheet.close() } }
                                }
                            }
                        }
                    }
                }
            }
            Row {
                anchors.right: parent.right
                anchors.rightMargin: 20
                anchors.verticalCenter: parent.verticalCenter
                spacing: 8
                MacButton {
                    icon: "face"
                    text: "Complete profile"
                    visible: (sheet.p.strength || 0) < 0.995
                    onClicked: {
                        // lock onto the person the user clicked in the live view, if that is who this is
                        backend.startGuide(sheet.ident, backend.selected)
                        sheet.guideRequested()
                        sheet.close()
                    }
                }
                MacButton {
                    visible: sheet.p.unnamed === true
                    icon: "hide"
                    text: "Hide"
                    onClicked: { backend.hideIdentity(sheet.ident); sheet.close() }
                }
                MacButton {
                    text: "Done"
                    kind: "primary"
                    onClicked: {
                        if (nameField.text.trim() !== "" && nameField.text !== sheet.p.name) backend.nameIdentity(sheet.ident, nameField.text)
                        sheet.close()
                    }
                }
            }
        }
    }
}
