import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Effects
import "."

// "Who is this?" popover: type a new name, or pick an existing person to add these faces to them.
Popup {
    id: pop
    property int subjectKey: 0      // live subject (from the Live view)
    property int ident: 0           // or a gallery identity (unnamed person)
    property var matches: []
    parent: Overlay.overlay
    anchors.centerIn: parent
    width: 340
    padding: 18
    modal: true
    focus: true
    closePolicy: Popup.CloseOnEscape | Popup.CloseOnPressOutside
    onOpened: { field.text = ""; matches = []; field.forceActiveFocus() }

    Overlay.modal: Rectangle {
        color: Theme.scrim
        Behavior on opacity { NumberAnimation { duration: Theme.normal } }
    }
    enter: Transition {
        NumberAnimation { property: "opacity"; from: 0; to: 1; duration: 160 }
        NumberAnimation { property: "scale"; from: 0.94; to: 1; duration: 220; easing.type: Easing.OutCubic }
    }
    exit: Transition {
        NumberAnimation { property: "opacity"; from: 1; to: 0; duration: 120 }
        NumberAnimation { property: "scale"; from: 1; to: 0.97; duration: 120 }
    }
    background: Item {
        RectangularShadow { anchors.fill: bg; radius: bg.radius; blur: 36; offset.y: 12; color: Theme.shadow }
        Rectangle {
            id: bg
            anchors.fill: parent
            radius: 14
            color: Theme.card
            border.width: 0.5
            border.color: Theme.hairline
        }
    }

    function save(name) {
        if (!name || !name.trim()) return
        if (pop.ident > 0) backend.nameIdentity(pop.ident, name)
        else backend.nameSubject(pop.subjectKey, name)
        pop.close()
    }

    contentItem: Column {
        spacing: 12
        Row {
            spacing: 10
            Icon { name: "pencil"; size: 18; color: Theme.accent; anchors.verticalCenter: parent.verticalCenter }
            Text {
                text: "Who is this?"
                font.family: Theme.font; font.pixelSize: 15; font.weight: Font.Bold
                color: Theme.text
                anchors.verticalCenter: parent.verticalCenter
            }
        }
        Text {
            width: parent.width
            wrapMode: Text.WordWrap
            text: "Add a name to recognise them from now on. Choosing an existing person adds these faces to their profile."
            font.family: Theme.font; font.pixelSize: 12
            color: Theme.secondary
            lineHeight: 1.15
        }
        MacField {
            id: field
            width: parent.width
            placeholderText: "Name"
            onTextChanged: pop.matches = backend.nameSuggestions(text, pop.ident)
            onAccepted: pop.save(text)
        }
        Column {
            width: parent.width
            spacing: 2
            visible: pop.matches.length > 0
            Repeater {
                model: pop.matches
                delegate: Rectangle {
                    width: parent.width
                    height: 36
                    radius: 8
                    color: mma.containsMouse ? Theme.accentSoft : "transparent"
                    Row {
                        anchors.left: parent.left
                        anchors.leftMargin: 6
                        anchors.verticalCenter: parent.verticalCenter
                        spacing: 10
                        Avatar { size: 26; tid: modelData.avatar; name: modelData.name; anchors.verticalCenter: parent.verticalCenter }
                        Text {
                            text: "Add to " + modelData.name
                            font.family: Theme.font; font.pixelSize: 13
                            color: Theme.text
                            anchors.verticalCenter: parent.verticalCenter
                        }
                    }
                    MouseArea {
                        id: mma
                        anchors.fill: parent
                        hoverEnabled: true
                        cursorShape: Qt.PointingHandCursor
                        onClicked: pop.save(modelData.name)
                    }
                }
            }
        }
        Row {
            anchors.right: parent.right
            spacing: 8
            MacButton { text: "Cancel"; onClicked: pop.close() }
            MacButton { text: "Save"; kind: "primary"; onClicked: pop.save(field.text) }
        }
    }
}
